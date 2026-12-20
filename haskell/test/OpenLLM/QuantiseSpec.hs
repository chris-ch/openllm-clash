module OpenLLM.QuantiseSpec (spec) where

import Clash.Prelude
import qualified Data.List as L
import Data.Maybe (catMaybes)
import OpenLLM.Quantise (Scale(..), quantiser)
import OpenLLM.Reference (quantise)
import OpenLLM.Vectors (field, readVectors, single)
import Test.Hspec
import Test.QuickCheck
import qualified Prelude as P

-- | Convert vectors one after the other, waiting for the converter to be ready. Results for each vector.
convert :: Int -> [[Integer]] -> [([Integer], Integer, Int)]
convert bits vectors = split (P.drop 1 (sampleN cycles (bundle (out, scale))))
 where
  cycles = P.sum [P.length v `div` 2 + 100 | v <- vectors]
  groups v = let gs = chunks v in P.zip gs (P.map (== P.length gs) [1 ..])
  chunks [] = []
  chunks v = let (a, b) = L.splitAt 4 v in L.foldr (\x r -> fromInteger x +>> r) (repeat 0) a : chunks b
  (out, scale) = withClockResetEnable clockGen resetGen enableGen run
  run :: HiddenClockResetEnable System
      => (Signal System (Maybe (Index 1536, Vec 4 (Signed 8))), Signal System (Maybe Scale))
  run = (o, s)
   where
    (ready, o, s) = quantiser (pure (bits == 11)) input
    waiting = register (P.concatMap groups vectors) ((\r w -> if r then P.drop 1 w else w) <$> ready <*> waiting)
    input = (\case { (x : _) -> Just x; [] -> Nothing }) <$> waiting
  split [] = []
  split steps = case L.break ((/= Nothing) . P.snd) steps of
    (before, (_, Just (Scale m e)) : rest) ->
      let found = catMaybes (P.map P.fst before)
      in if P.map (P.fromIntegral . P.fst) found == [0 .. P.length found - 1]
           then (P.concatMap (P.map toInteger . toList . P.snd) found, toInteger m, P.fromIntegral e) : split rest
           else error "elements out of order"
    _ -> []

spec :: Spec
spec = describe "INT8 converter" $ do
  cases <- runIO (readVectors "quantise")

  it "reproduces the vectors of the Python model" $ do
    P.length cases `shouldBe` 12
    P.sequence_
      [ convert (P.fromInteger (single "mantissa_bits" c)) [field "x" c]
          `shouldBe` [(field "q" c, single "mantissa" c, P.fromInteger (single "exponent" c))]
      | c <- cases ]

  it "converts consecutive vectors of any size and magnitude" $
    withMaxSuccess 200 $ forAll (elements [11, 16]) $ \bits ->
      forAll (choose (1, 4)) $ \count ->
      forAll (vectorOf count vectorOfAnySize) $ \vectors ->
        convert bits vectors === P.map (quantise bits) vectors

  it "fills its memory with 6,144 elements" $
    withMaxSuccess 2 $ forAll (vectorOf 6144 (choose (-2000000, 2000000))) $ \v ->
      convert 16 [v] === [quantise 16 v]
 where
  vectorOfAnySize = do
    groups <- choose (1, 32)
    size <- choose (0, 31 :: Int)
    let limit = 2 P.^ size :: Integer
    vectorOf (4 * groups) (frequency [(6, choose (-limit, limit - 1)), (1, pure (-limit)), (1, pure (limit - 1))])
