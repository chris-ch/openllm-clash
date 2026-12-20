{-# OPTIONS_GHC -Wno-orphans #-}
module OpenLLM.TransformerSpec (spec) where

import Clash.Prelude hiding (delayed, generate)
import qualified Data.IntMap.Strict as M
import qualified Data.List as L
import Data.Maybe (catMaybes, isJust)
import OpenLLM.Engine.Engine (Beat)
import OpenLLM.Candidates (Candidate(..))
import OpenLLM.Transformer.Layout
import OpenLLM.Transformer.Reader (Burst(..))
import OpenLLM.Transformer.Transformer
import OpenLLM.Reference (quantise)
import OpenLLM.ReferenceModel (Caches, Tables(..), cacheImage, image, randomModel, rotary, runModel)
import OpenLLM.Vectors (field, readVectors)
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

step :: Dram -> Maybe Burst -> Bool -> Maybe Write -> Dram
step d@Dram{..} burst taken write =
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
  content' = L.foldl' (\m (_, w) -> store w m) content due
  delayed' = [(n - 1, w) | (n, w) <- waiting] P.++ [(1000, w) | Just w <- [write], chance 4096 d]

store :: Write -> M.IntMap Integer -> M.IntMap Integer
store (Write a mask v) = M.alter (Just . merge . maybe 0 id) (P.fromIntegral a)
 where
  wide = toInteger (pack (map (\b -> if b == high then maxBound else 0 :: BitVector 8) (bv2v mask)))
  merge old = (toInteger v .&. wide) .|. (old .&. (2 P.^ (512 :: Int) - 1 - wide))

-- | Runs tokens one after the other. The candidates after each, and the number of busy cycles.
run :: Shape -> Bool -> M.IntMap Integer -> [Start] -> ([[(Int, Integer)]], Int)
run shape withStalls memory tokens = (P.map (P.snd . P.last) (pieces outputs), P.length (P.filter P.fst outputs))
 where
  -- Each run is a piece of busy cycles and the first cycle after it.
  pieces os = case L.dropWhile (not . P.fst) os of
    [] -> []
    os' -> let (active, rest) = L.span P.fst os' in (active P.++ P.take 1 rest) : pieces rest
  outputs = P.map P.snd (P.takeWhile (not . P.fst) (sampleN (400000 * P.length tokens) (bundle (finished, bundle (active, found)))))
  (finished, active, found) = withClockResetEnable clockGen resetGen enableGen simulation
  simulation :: HiddenClockResetEnable System => (Signal System Bool, Signal System Bool, Signal System [(Int, Integer)])
  simulation = ( (\l b s -> P.null l && not b && not s) <$> list <*> busy <*> started, busy
               , P.map (\c -> (P.fromIntegral (token c), toInteger (logit c))) . catMaybes . toList <$> best )
   where
    dram = register (Dram memory [] Nothing [] 1 withStalls) (step <$> dram <*> burst <*> taken <*> write)
    (busy, best, Requests{burst = burst, taken = taken, write = write}) =
      transformer shape start (Memory (chance 1024 <$> dram) (fmap fromInteger . shown <$> dram :: Signal System (Maybe Beat))
                                      (chance 4096 <$> dram) (P.null . delayed <$> dram))
    list = register tokens ((\go l -> if isJust go then P.drop 1 l else l) <$> start <*> list)
    -- Busy starts one cycle after the start.
    started = register True (isJust <$> start)
    start = (\l b s -> case l of { (t : _) | not b && not s -> Just t; _ -> Nothing }) <$> list <*> busy <*> started

chunks :: Int -> [a] -> [[a]]
chunks _ [] = []
chunks n xs = let (a, b) = L.splitAt n xs in a : chunks n b

spec :: Spec
spec = parallel $ describe "Transformer" $ do
  table <- runIO (P.head <$> readVectors "tables")
  let tables = Tables (field "rsqrt_1_to_2" table, field "rsqrt_2_to_4" table) (field "silu" table) (field "exp2" table)

  it "has the memory layout of the documentation" $ do
    P.map (\p -> offset qwen3 p * 64) ([AttentionNorm] P.++ P.map Weights [Query, Key, Value] P.++ [HeadNorms, Weights Output, FeedNorm, Weights Gate, Weights Down, Weights Up])
      `shouldBe` [0, 0x2000, 0x222000, 0x332000, 0x442000, 0x443000, 0x663000, 0x665000, 0xCC5000, 0x1325000]
    layerStride qwen3 * 64 `shouldBe` 26759168
    embeddingAt + matrixBeats qwen3 Embedding `shouldBe` finalNormAt
    P.map P.fst (rotary 5) `shouldBe` field "rotary_cos_position_5" table
    P.map P.snd (rotary 5) `shouldBe` field "rotary_sin_position_5" table

  -- Random models and tokens. Candidates are only computed where wanted.
  let check shape count stalls earlier wishes = do
        model <- generate (randomModel shape count)
        caches <- generate (vectorOf count (vectorOf (kvHeads shape) ((,) <$> vectorOf earlier (vectorOfSize 17) <*> vectorOf earlier (vectorOfSize 18)))) :: IO [Caches]
        tokens <- generate (vectorOf (P.length wishes) (choose (0, vocabulary shape - 1)))
        let memory = M.fromList (image shape model P.++ P.concat (P.zipWith (cacheImage shape) [0 ..] caches))
            results = P.tail (P.map P.snd (P.scanl (\(c, _) t -> runModel tables model c t) (caches, []) tokens))
            starts = [Start (P.fromIntegral t) p w (P.fromIntegral count) | (t, p, w) <- P.zip3 tokens [P.fromIntegral earlier ..] wishes]
            (found, cycles) = run shape stalls memory starts
        P.length found `shouldBe` P.length wishes
        [f | (f, True) <- P.zip found wishes] `shouldBe` [r | (r, True) <- P.zip results wishes]
        P.putStrLn ("    " P.++ show cycles P.++ " cycles")

  it "generates from an empty cache with three layers, skipping the output of the first token" $
    check (Shape 1 300) 3 False 0 [False, True, True]
  it "generates with two KV heads across a block of scales, with a memory that stalls" $
    check (Shape 2 100) 1 True 31 [True, True]

vectorOfSize :: Int -> Gen ([Integer], Integer, Int)
vectorOfSize size = quantise 11 <$> vectorOf 128 (choose (-2 P.^ size, 2 P.^ size))
