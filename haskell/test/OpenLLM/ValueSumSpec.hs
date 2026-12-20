module OpenLLM.ValueSumSpec (spec) where

import Clash.Prelude
import qualified Data.List as L
import Data.Maybe (catMaybes)
import OpenLLM.Reference (attentionWeights, quantised, weightedValues)
import OpenLLM.ValueSum (ValueBeat(..), valueSum)
import OpenLLM.Vectors (field, single, testVector, testVectors)
import Test.Hspec
import Test.QuickCheck
import qualified Prelude as P

type Scaled = ([Integer], Integer, Int)

chunks :: Int -> [a] -> [[a]]
chunks _ [] = []
chunks n xs = let (a, b) = L.splitAt n xs in a : chunks n b

-- | The beats of one sum, from the exponentials of both query heads and the V vectors.
beatsOf :: ([Integer], [Integer]) -> [Scaled] -> [ValueBeat]
beatsOf (e0, e1) vs =
  [ ValueBeat (fromInteger a :> fromInteger b :> Nil) (fromInteger m) (P.fromIntegral e)
              (i == 1) (i == P.length vs) (pack' half)
  | (i, a, b, (v, m, e)) <- L.zip4 [1 ..] e0 e1 vs, half <- chunks 64 v ]
 where
  pack' = fromInteger . L.foldr (\x rest -> rest * 256 + x `mod` 256) 0

-- | Feed sums one after the other, with gaps. Both heads' results for each sum.
unitResults :: [Maybe ValueBeat] -> Int -> [([Integer], [Integer])]
unitResults beats sums =
  [ (P.map (toInteger . (!! (0 :: Index 2)) . P.snd) r, P.map (toInteger . (!! (1 :: Index 2)) . P.snd) r)
  | r <- chunks 128 (checked results) ]
 where
  checked r | P.map (P.fromIntegral . P.fst) r == P.concat (P.replicate (P.length r `div` 128) [0 .. 127 :: Int]) = r
            | otherwise = error "elements out of order"
  results = catMaybes (sampleN (P.length beats + 260 * sums + 20) output)
  output = withClockResetEnable clockGen resetGen enableGen harness
  harness :: HiddenClockResetEnable System => Signal System (Maybe (Index 128, Vec 2 (Signed 32)))
  harness = o
   where
    (ready, o) = valueSum input
    waiting = register beats ((\r w -> if r then P.drop 1 w else w) <$> ready <*> waiting)
    input = (\case { (x : _) -> x; [] -> Nothing }) <$> waiting

withGaps :: [a] -> Gen [Maybe a]
withGaps xs = P.concat <$> P.mapM (\x -> do { n <- frequency [(4, pure 0), (1, choose (1, 3))]; pure (P.replicate n Nothing P.++ [Just x]) }) xs

spec :: Spec
spec = describe "V accumulation unit" $ do
  cases <- runIO (testVectors "attention")
  tables <- runIO (testVector "tables")

  it "reproduces an attention head of the Python model" $ do
    (c : _) <- pure cases
    let scaled name = L.zip3 (chunks 128 (field name c)) (field (name P.++ "_mantissa") c)
                             (P.map P.fromInteger (field (name P.++ "_exponent") c))
        q = (field "q" c, single "q_mantissa" c, P.fromInteger (single "q_exponent" c))
        es = attentionWeights (field "exp2" tables) q (scaled "k")
    unitResults (P.map Just (beatsOf (es, es) (scaled "v"))) 1 `shouldBe` [(field "y" c, field "y" c)]

  it "adds random vectors for two query heads, with gaps and consecutive sums" $
    withMaxSuccess 40 $ forAll (choose (1, 3)) $ \count -> forAll (vectorOf count anySum) $ \sums ->
      forAll (withGaps (P.concatMap (P.uncurry beatsOf) sums)) $ \beats ->
        unitResults beats count === [(weightedValues e0 vs, weightedValues e1 vs) | ((e0, e1), vs) <- sums]

  it "holds the largest sum of a full context of 8,192 positions" $ do
    let v = (P.replicate 64 127 P.++ P.replicate 64 (-127), 2047, -13)  -- the largest V scale that S16.16 values can give
        vs = P.replicate 8192 v
        es = P.replicate 8192 131072
    unitResults (P.map Just (beatsOf (es, es) vs)) 1 `shouldBe` [(weightedValues es vs, weightedValues es vs)]
 where
  anySum = do
    positions <- choose (1, 12)
    size <- choose (2, 30 :: Int)
    vs <- vectorOf positions (P.map toInteger <$> vectorOf 128 (choose (-(2 P.^ size), 2 P.^ size - 1 :: Int)))
    e0 <- exponentialsFor positions
    e1 <- exponentialsFor positions
    pure ((e0, e1), P.map (quantised 11) vs)
  -- The best position always has exactly 1.
  exponentialsFor n = do
    best <- choose (0, n - 1)
    others <- vectorOf n (frequency [(3, choose (0, 131072)), (2, choose (0, 50)), (1, pure 0)])
    pure [if i == best then 131072 else o | (i, o) <- P.zip [0 ..] others]
