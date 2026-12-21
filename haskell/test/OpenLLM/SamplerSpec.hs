module OpenLLM.SamplerSpec (spec) where

import Clash.Prelude hiding ((.&&.))
import Data.Maybe (catMaybes)
import OpenLLM.Candidates (Candidate(..), Token)
import qualified OpenLLM.Reference as Reference
import OpenLLM.Sampler
import OpenLLM.Vectors (field, testVector)
import Test.Hspec
import Test.QuickCheck
import qualified Prelude as P

-- | The choice as described in "Random choice" in doc/qwen3-numerics.md.
reference :: [Integer] -> Settings -> Integer -> [Maybe Candidate] -> Token
reference table (Settings s p) r list
  | s == 0 || p == 0 || P.length present < 2 = token first
  | otherwise = P.head ([token c | (c, w, b) <- P.zip3 present weights befores, b + w > target] P.++ [token first])
 where
  present = catMaybes list
  first = P.head present
  weights = [Reference.exponential table (P.min 1048575 ((toInteger (logit first) - toInteger (logit c)) * toInteger s)) | c <- present]
  total = P.sum weights
  befores = P.scanl (+) 0 weights
  kept = P.sum [w | (w, b) <- P.zip weights befores, b * 65535 < toInteger p * total]
  target = (r * kept) `div` 65536

randomRequest :: Gen Request
randomRequest = do
  n <- elements [1, 2, 3, 20, 20] >>= \m -> choose (1, m)
  best <- choose (-8000000, 8000000)
  steps <- vectorOf (n - 1) (oneof [choose (0, 300), choose (0, 3000), pure 0])
  let logits = P.scanl (-) best steps
  tokens' <- vectorOf n (choose (0, 151935))
  let present = P.zipWith (\t l -> Just (Candidate (P.fromInteger t) (P.fromInteger l))) tokens' logits
  s <- oneof [pure 0, choose (1, 2000), choose (0, 65535 :: Integer)]
  p <- oneof [pure 0, pure 65535, choose (0, 65535 :: Integer)]
  r <- choose (0, 65535 :: Integer)
  pure (Request (vectorOf20 (present P.++ P.replicate (20 - n) Nothing)) (Settings (P.fromInteger s) (P.fromInteger p)) (P.fromInteger r))

-- | One request every 120 cycles; the choices in turn.
choices :: [Request] -> [Token]
choices requests = catMaybes (sampleN (120 * P.length requests + 200) output)
 where
  output = withClockResetEnable @System clockGen resetGen enableGen (sampler (fromList (P.replicate 4 Nothing P.++ P.concatMap spaced requests P.++ P.repeat Nothing)))
  spaced q = Just q : P.replicate 119 Nothing

spec :: Spec
spec = describe "Sampler" $ do
  table <- runIO (field "exp2" <$> testVector "tables")

  it "chooses as the reference does, for random candidates and settings" $
    forAll (vectorOf 300 randomRequest) $ \requests ->
      let expected = [reference table s (toInteger r) (toList l) | Request l s r <- requests]
          found = choices requests
      in P.length found === P.length expected .&&.
         conjoin [counterexample (show q) (f === e) | (q, f, e) <- P.zip3 requests found expected]

  it "follows the probabilities" $ do
    -- exp(-1) and exp(-2) relative to the best one, all kept: 0.665, 0.245, 0.090.
    let list = vectorOf20 (P.map Just [Candidate 7 512, Candidate 8 256, Candidate 9 0] P.++ P.replicate 17 Nothing)
        found = choices [Request list (Settings 256 65535) (P.fromIntegral r) | r <- [0, 64 .. 65535 :: Int]]
        part t = P.fromIntegral (P.length (P.filter (== t) found)) / 1024 :: Double
    (part 7, part 8, part 9) `shouldSatisfy` (\(a, b, c) -> P.abs (a - 0.665) < 0.002 && P.abs (b - 0.245) < 0.002 && P.abs (c - 0.090) < 0.002)

  it "keeps only the best candidates that together reach top p" $ do
    let list = vectorOf20 (P.map Just [Candidate 7 512, Candidate 8 256, Candidate 9 0] P.++ P.replicate 17 Nothing)
    P.foldr P.max 0 (choices [Request list (Settings 256 (P.round (0.85 * 65535 :: Double))) r | r <- [0, 1024 .. 65535]]) `shouldBe` 8
    P.foldr P.max 0 (choices [Request list (Settings 256 (P.round (0.6 * 65535 :: Double))) r | r <- [0, 1024 .. 65535]]) `shouldBe` 7

  it "changes its random state as xorshift32 does" $
    P.take 3 (P.iterate nextRandom 1) `shouldBe` [1, 270369, 67634689]

-- | From a list of exactly 20.
vectorOf20 :: [a] -> Vec 20 a
vectorOf20 xs = P.foldr (+>>) (repeat (P.head xs)) xs
