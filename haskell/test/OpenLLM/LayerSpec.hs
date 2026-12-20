{-# OPTIONS_GHC -Wno-orphans #-}
module OpenLLM.LayerSpec (spec) where

import Clash.Prelude hiding (delayed, generate)
import qualified Data.IntMap.Strict as M
import qualified Data.List as L
import Data.Maybe (catMaybes, isJust)
import OpenLLM.Engine.Engine (Beat)
import OpenLLM.Layer.Layer
import OpenLLM.Layer.Layout
import OpenLLM.Layer.Reader (Burst(..))
import OpenLLM.Reference (quantise)
import OpenLLM.ReferenceLayer (Caches, Tables(..), cacheImage, image, randomModel, rotary, runLayer)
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

data Action
  = Put HiddenPlace (Vec 4 (Signed 32))
  | Go Start
  | Get HiddenPlace
  deriving (Generic, NFDataX, Show)

-- | Runs a layer for tokens one after the other. Hidden states afterwards, and the number of busy cycles.
run :: Shape -> Bool -> M.IntMap Integer -> Int -> [(Int, [Integer])] -> ([[Integer]], Int)
run shape withStalls memory number tokens = (chunks (modelSize shape) (P.concat (catMaybes (P.map P.fst outputs))), P.length (P.filter P.snd outputs))
 where
  groupCount = modelSize shape `div` 4
  actions = P.concat
    [ [Put (P.fromIntegral i) (vec v) | (i, v) <- P.zip [0 :: Int ..] (chunks 4 x)]
      P.++ [Go (Start (P.fromIntegral number) (P.fromIntegral p))] P.++ [Get (P.fromIntegral i) | i <- [0 .. groupCount - 1]]
    | (p, x) <- tokens ]
  vec = L.foldr (\x r -> fromInteger x +>> r) (repeat 0)
  outputs = P.map P.snd (P.takeWhile (not . P.fst) (sampleN (200000 * P.length tokens) (bundle (finished, bundle (found, active)))))
  (finished, found, active) = withClockResetEnable clockGen resetGen enableGen simulation
  simulation :: HiddenClockResetEnable System => (Signal System Bool, Signal System (Maybe [Integer]), Signal System Bool)
  simulation = (register False (register False (register False (P.null <$> list))), results, busy)
   where
    dram = register (Dram memory [] Nothing [] 1 withStalls) (step <$> dram <*> burst <*> taken <*> write)
    (busy, hidden, Requests{burst = burst, taken = taken, write = write}) =
      layer shape start load peek (Memory (chance 1024 <$> dram) (fmap fromInteger . shown <$> dram :: Signal System (Maybe Beat))
                                          (chance 4096 <$> dram) (P.null . delayed <$> dram))
    list = register actions (next <$> busy <*> started <*> list)
    -- Busy starts one cycle after the start.
    started = register False ((\l b -> case l of { (Go _ : _) -> not b; _ -> False }) <$> list <*> busy)
    next b s l = if b || s then l else P.drop 1 l
    start = (\l b s -> case l of { (Go g : _) | not b && not s -> Just g; _ -> Nothing }) <$> list <*> busy <*> started
    idle = (\b s -> not b && not s) <$> busy <*> started
    load = (\l i -> case l of { (Put i' v : _) | i -> Just (i', v); _ -> Nothing }) <$> list <*> idle
    peek = (\case { (Get i : _) -> i; _ -> 0 }) <$> list
    asked = (\l i -> case l of { (Get _ : _) -> i; _ -> False }) <$> list <*> idle
    results = (\ok v -> if ok then Just (P.map toInteger (toList v)) else Nothing) <$> register False (register False asked) <*> hidden

chunks :: Int -> [a] -> [[a]]
chunks _ [] = []
chunks n xs = let (a, b) = L.splitAt n xs in a : chunks n b

spec :: Spec
spec = parallel $ describe "Layer" $ do
  table <- runIO (P.head <$> readVectors "tables")
  let tables = Tables (field "rsqrt_1_to_2" table, field "rsqrt_2_to_4" table) (field "silu" table) (field "exp2" table)
      small = Shape 2

  it "has the memory layout of the documentation" $ do
    P.map (\p -> offset qwen3 p * 64) ([AttentionNorm] P.++ P.map Weights [Query, Key, Value] P.++ [HeadNorms, Weights Output, FeedNorm, Weights Gate, Weights Down, Weights Up])
      `shouldBe` [0, 0x2000, 0x222000, 0x332000, 0x442000, 0x443000, 0x663000, 0x665000, 0xCC5000, 0x1325000]
    layerStride qwen3 * 64 `shouldBe` 26759168
    P.map P.fst (rotary 5) `shouldBe` field "rotary_cos_position_5" table
    P.map P.snd (rotary 5) `shouldBe` field "rotary_sin_position_5" table

  let check stalls earlier = do
        model <- generate (randomModel small)
        caches <- generate (vectorOf (kvHeads small) ((,) <$> vectorOf earlier (vectorOfSize 17) <*> vectorOf earlier (vectorOfSize 18))) :: IO Caches
        xs <- generate (vectorOf 2 (vectorOf (modelSize small) (choose (-300000, 300000))))
        let memory = M.fromList (image small 3 model P.++ cacheImage small 3 caches)
            expected = P.tail (P.map P.snd (P.scanl (\(c, _) x -> runLayer tables model c x) (caches, []) xs))
            (found, cycles) = run small stalls memory 3 (P.zip [earlier ..] xs)
        found `shouldBe` expected
        P.putStrLn ("    " P.++ show (cycles `div` 2) P.++ " cycles per token")

  it "computes two tokens from an empty cache" $ check False 0
  it "computes two tokens across a block of scales, with a memory that stalls" $ check True 31

vectorOfSize :: Int -> Gen ([Integer], Integer, Int)
vectorOfSize size = quantise 11 <$> vectorOf 128 (choose (-2 P.^ size, 2 P.^ size))
