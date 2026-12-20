module OpenLLM.TransformerSpec (spec) where

import Clash.Prelude hiding (delayed, generate)
import qualified Data.IntMap.Strict as M
import qualified Data.List as L
import Data.Maybe (catMaybes, fromMaybe, isJust)
import OpenLLM.Engine.Engine (Beat)
import OpenLLM.Candidates (Candidate(..))
import OpenLLM.Transformer.Layout
import OpenLLM.Transformer.Reader (Burst(..))
import OpenLLM.Transformer.Transformer
import OpenLLM.Reference (quantised)
import OpenLLM.ReferenceModel (Caches, Tables(..), cacheImage, image, randomModel, rotary, modelResult)
import OpenLLM.Vectors (field, testVector)
import Test.Hspec
import Test.QuickCheck (Gen, choose, generate, vectorOf)
import qualified Prelude as P

-- | DRAM. Writes become visible after 1,000 cycles, so that reading too early is noticed.
data Dram = Dram
  { content :: M.IntMap Integer
  , wanted  :: [Int]
  , shown   :: Maybe Integer
  , delayed :: [(Int, Write)]        -- ^ cycles left
  , dice    :: Int
  , stalls  :: Bool
  }

instance NFDataX Dram where
  deepErrorX = errorX
  hasUndefined = const False
  ensureSpine = id
  rnfX = const ()

chance :: Int -> Dram -> Bool
chance salt Dram{..} = not stalls || (dice `div` salt) `mod` 4 /= 0

nextDram :: Dram -> Maybe Burst -> Bool -> Maybe Write -> Dram
nextDram d@Dram{..} burst taken writeRequest =
  content' `seq` dice' `seq` d { content = content', wanted = wanted', shown = shown', delayed = delayed', dice = dice' }
 where
  dice' = (dice * 1103515245 + 12345) `mod` 2147483648
  more = case burst of
    Just (Burst a n) | chance 1024 d -> if a .&. 63 + resize n > 64 then error "burst crosses 4 KiB" else [P.fromIntegral a ..  P.fromIntegral a + P.fromIntegral n - 1]
    _ -> []
  (shown', rest)
    | isJust shown && not taken = (shown, wanted)
    | (a : as) <- wanted, chance 65536 d = (Just (M.findWithDefault (error ("read of empty address " P.++ show a)) a content), as)
    | otherwise = (Nothing, wanted)
  wanted' = if P.null more then rest else rest P.++ more
  (due, waiting) = L.partition ((== 0) . P.fst) delayed
  content' = L.foldl' (\m (_, w) -> updatedContent w m) content due
  delayed' = [(n - 1, w) | (n, w) <- waiting] P.++ [(1000, w) | chance 4096 d, Just w <- [writeRequest]]

updatedContent :: Write -> M.IntMap Integer -> M.IntMap Integer
updatedContent (Write a mask v) = M.alter (Just . mergedBeat . fromMaybe 0) (P.fromIntegral a)
 where
  wide = toInteger (pack (map (\b -> if b == high then maxBound else 0 :: BitVector 8) (bv2v mask)))
  mergedBeat old = (toInteger v .&. wide) .|. (old .&. (2 P.^ (512 :: Int) - 1 - wide))

-- | Runs passes one after the other. The candidates of all lanes after each, and the number of busy cycles.
modelRun :: Shape -> Bool -> M.IntMap Integer -> [Start] -> ([[[(Int, Integer)]]], Int)
modelRun shape withStalls memory tokens = (P.map (P.snd . P.last) (pieces outputs), P.length (P.filter P.fst outputs))
 where
  -- Each run is a piece of busy cycles and the first cycle after it.
  pieces os = case L.dropWhile (not . P.fst) os of
    [] -> []
    os' -> let (piece, rest) = L.span P.fst os' in (piece P.++ P.take 1 rest) : pieces rest
  outputs = P.map P.snd (P.takeWhile (not . P.fst) (sampleN (1000000 * P.length tokens) (bundle (finished, bundle (active, found)))))
  (finished, active, found) = withClockResetEnable clockGen resetGen enableGen simulation
  simulation :: HiddenClockResetEnable System => (Signal System Bool, Signal System Bool, Signal System [[(Int, Integer)]])
  simulation = ( (\l b s -> P.null l && not b && not s) <$> list <*> busy <*> started, busy
               , P.map (P.map (\c -> (P.fromIntegral (token c), toInteger (logit c))) . catMaybes . toList) . toList <$> best )
   where
    dram = register (Dram memory [] Nothing [] 1 withStalls) (nextDram <$> dram <*> burst <*> taken <*> writeRequest)
    (busy, best, Requests{burst = burst, taken = taken, writeRequest = writeRequest}) =
      transformer shape start (Memory (chance 1024 <$> dram) (fmap fromInteger . shown <$> dram :: Signal System (Maybe Beat))
                                      (chance 4096 <$> dram) (P.null . delayed <$> dram))
    list = register tokens ((\enable l -> if isJust enable then P.drop 1 l else l) <$> start <*> list)
    -- Busy starts one cycle after the start.
    started = register True (isJust <$> start)
    start = (\l b s -> case l of { (t : _) | not b && not s -> Just t; _ -> Nothing }) <$> list <*> busy <*> started

spec :: Spec
spec = parallel $ describe "Transformer" $ do
  table <- runIO (testVector "tables")
  let tables = Tables (field "rsqrt_1_to_2" table, field "rsqrt_2_to_4" table) (field "silu" table) (field "exp2" table)

  it "has the memory layout of the documentation" $ do
    P.map (\p -> offset qwen3 p * 64) ([AttentionNorm] P.++ P.map Weights [Query, Key, Value] P.++ [HeadNorms, Weights Output, FeedNorm, Weights Gate, Weights Down, Weights Up])
      `shouldBe` [0, 0x2000, 0x222000, 0x332000, 0x442000, 0x443000, 0x663000, 0x665000, 0xCC5000, 0x1325000]
    layerStride qwen3 * 64 `shouldBe` 26759168
    embeddingAt + matrixBeats qwen3 Embedding `shouldBe` finalNormAt
    P.map P.fst (rotary 5) `shouldBe` field "rotary_cos_position_5" table
    P.map P.snd (rotary 5) `shouldBe` field "rotary_sin_position_5" table

  -- Random models and tokens, in passes of the given sizes. Candidates are only computed where wanted.
  let comparison shape count stalls earlier passes = do
        model <- generate (randomModel shape count)
        caches <- generate (vectorOf count (vectorOf (kvHeads shape) ((,) <$> vectorOf earlier (vectorOfSize 17) <*> vectorOf earlier (vectorOfSize 18)))) :: IO [Caches]
        tokens <- generate (vectorOf (P.sum (P.map P.fst passes)) (choose (0, vocabulary shape - 1)))
        let memory = M.fromList (image shape model P.++ P.concat (P.zipWith (cacheImage shape) [0 ..] caches))
            results = P.drop 1 (P.map P.snd (P.scanl (\(c, _) t -> modelResult tables model c t) (caches, []) tokens))
            firsts = P.scanl (+) 0 (P.map P.fst passes)
            starts = [ Start (L.foldr (\t v -> P.fromIntegral t +>> v) (repeat 0) (P.take n (P.drop from tokens))) (P.fromIntegral (n - 1))
                             (P.fromIntegral (earlier + from)) w (P.fromIntegral count)
                     | (from, (n, w)) <- P.zip firsts passes ]
            (found, cycles) = modelRun shape stalls memory starts
        P.length found `shouldBe` P.length passes
        [P.take n f | (f, (n, True)) <- P.zip found passes] `shouldBe` [P.take n (P.drop from results) | (from, (n, True)) <- P.zip firsts passes]
        P.putStrLn ("    " P.++ show cycles P.++ " cycles")

  it "generates from an empty cache with three layers, skipping the output of the first token" $
    comparison (Shape 1 300) 3 False 0 [(1, False), (1, True)]
  it "runs four positions in one pass, then one more" $
    comparison (Shape 1 60) 2 False 0 [(4, True), (1, True)]
  it "runs passes of three and two positions, skipping the output of the first pass" $
    comparison (Shape 1 60) 1 True 3 [(3, False), (2, True)]
  it "runs two KV heads and four positions across a block of scales, with a memory that stalls" $
    comparison (Shape 2 40) 1 True 30 [(4, True)]

vectorOfSize :: Int -> Gen ([Integer], Integer, Int)
vectorOfSize size = quantised 11 <$> vectorOf 128 (choose (-(2 P.^ size), 2 P.^ size))
