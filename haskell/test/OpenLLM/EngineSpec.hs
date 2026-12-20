module OpenLLM.EngineSpec (spec) where

import Clash.Prelude
import qualified Data.List as L
import Data.Maybe (catMaybes)
import OpenLLM.Engine.Engine (Beat, Mode(..), Row(..), engine)
import OpenLLM.Engine.Rescaler (rescaler)
import OpenLLM.Vectors (Case, field, testVectors, single)
import Test.Hspec
import Test.QuickCheck
import qualified Prelude as P

-- | Pack elements of the given width into beats, element 0 in the lowest bits.
beatsOf :: Int -> [Integer] -> [Beat]
beatsOf width xs = P.map pack' (chunks (512 `div` width) xs)
 where
  pack' = fromInteger . L.foldr (\v rest -> rest * 2 P.^ width + v `mod` 2 P.^ width) 0

chunks :: Int -> [a] -> [[a]]
chunks _ [] = []
chunks n xs = let (a, b) = L.splitAt n xs in a : chunks n b

vectorFrom :: [Integer] -> Vec 128 (Signed 8)
vectorFrom xs = L.foldr (\x v -> fromInteger x +>> v) (repeat 0) (L.take 128 (xs P.++ P.repeat 0))

-- | Feed beats, with gaps where 'Nothing', to an engine with one pair.
engineResults :: Row -> [Maybe Beat] -> ([[Integer]], [[Integer]]) -> [(Maybe Integer, Maybe Integer)]
engineResults row beats (vectorA, vectorB) =
  sampleN (P.length beats + 20) (bundle (out 0, out 1))
 where
  out i = fmap toInteger <$> results !! (i :: Index 2)
  results = withClockResetEnable clockGen resetGen enableGen harness
  harness :: HiddenClockResetEnable System => Vec 2 (Signal System (Maybe (Signed 32)))
  harness = head outputs
   where
    (address, outputs) = engine (pure row) (fromList (Nothing : Nothing : beats P.++ P.repeat Nothing))
                                ((memory vectorA :> memory vectorB :> Nil) :> Nil)
    memory rows = let table = P.map vectorFrom rows
                      rowAt n = if fromIntegral n < P.length table then table P.!! fromIntegral n else repeat 0
                  in register (repeat 0) (rowAt <$> address)

rowSum :: [Integer] -> [Integer] -> [Integer] -> Integer
rowSum weights scales x =
  P.sum (P.zipWith (*) scales (P.map P.sum (chunks 32 (P.zipWith (*) weights x))))

values :: Integer -> Integer -> Int -> Gen [Integer]
values lowest highest n = vectorOf n (frequency [(4, choose (lowest, highest)), (1, elements [lowest, highest])])

-- | Beats with random gaps, as the memory delivers them.
withGaps :: [a] -> Gen [Maybe a]
withGaps xs = P.concat <$> P.mapM (\x -> do { n <- frequency [(5, pure 0), (1, choose (1, 3))]; pure (P.replicate n Nothing P.++ [Just x]) }) xs

-- | Scale row sums that arrive back to back.
rescaled :: [Integer] -> Integer -> Integer -> [Integer]
rescaled sums mantissa amount = P.map toInteger (catMaybes (sampleN (P.length sums + 14) output))
 where
  output :: Signal System (Maybe (Signed 32))
  output = withClockResetEnable clockGen resetGen enableGen
    (rescaler (fromList (Nothing : Nothing : P.map (Just . fromInteger) sums P.++ P.repeat Nothing))
             (pure (fromInteger mantissa :: Unsigned 16)) (pure (fromInteger amount :: Unsigned 6)))

projection :: Case -> Expectation
projection c = do
  let weights = field "weights" c
      scales  = field "scales" c
      x       = field "x" c
      columns = P.length x
      row     = Row Weights (fromIntegral (columns `div` 2048)) (fromIntegral (columns `div` 128))
      parts   = chunks 128 x
      sums    = catMaybes [a | (a, _) <- engineResults row (P.map Just (beatsOf 8 scales P.++ beatsOf 4 weights)) (parts, parts)]
      amount  = single "exponent" c - single "matrix_exponent" c
      scaled  = rescaled sums (single "mantissa" c) amount
  sums `shouldBe` [rowSum weights scales x]
  scaled `shouldBe` [single "y" c]

spec :: Spec
spec = describe "Shared engine" $ do
  cases <- runIO (testVectors "multiply")

  it "reproduces the matrix rows of the Python model" $ do
    P.length cases `shouldBe` 2
    P.mapM_ projection cases

  it "multiplies weight rows back to back, for two positions, with gaps between beats" $
    withMaxSuccess 8 $ forAll (elements [2048, 6144]) $ \columns ->
      forAll (vectorOf 3 ((,) <$> values (-8) 7 columns <*> values 1 255 (columns `div` 32))) $ \rows ->
      forAll ((,) <$> values (-127) 127 columns <*> values (-127) 127 columns) $ \(x0, x1) ->
      forAll (withGaps (P.concat [beatsOf 8 s P.++ beatsOf 4 w | (w, s) <- rows])) $ \beats ->
        let row = Row Weights (fromIntegral (columns `div` 2048)) (fromIntegral (columns `div` 128))
            out = engineResults row beats (chunks 128 x0, chunks 128 x1)
        in (catMaybes [a | (a, _) <- out], catMaybes [b | (_, b) <- out])
             === ([rowSum w s x0 | (w, s) <- rows], [rowSum w s x1 | (w, s) <- rows])

  it "does not overflow on the largest possible rows" $
    P.sequence_
      [ catMaybes [(,) <$> a <*> b | (a, b) <- engineResults (Row Weights 3 48) (P.map Just (beatsOf 8 s P.++ beatsOf 4 w)) (chunks 128 x, chunks 128 y)]
          `shouldBe` [(-sign * largest, -other * largest)]
      | sign <- [1, -1], other <- [1, -1]
      , let largest = 6144 * 8 * 127 * 255; y = P.replicate 6144 (other * 127)
      , let w = P.replicate 6144 (-8); s = P.replicate 192 255; x = P.replicate 6144 (sign * 127) ]

  it "multiplies K vectors by two query heads" $
    withMaxSuccess 40 $ forAll (vectorOf 5 (values (-127) 127 128)) $ \ks ->
      forAll ((,) <$> values (-127) 127 128 <*> values (-127) 127 128) $ \(q0, q1) ->
      forAll (withGaps (P.concatMap (beatsOf 8) ks)) $ \beats ->
        let halves = P.zipWith (P.++) (chunks 64 q0) (chunks 64 q1)
            out = engineResults (Row KeyQuery 0 2) beats (halves, [])
            dot a b = P.sum (P.zipWith (*) a b)
        in catMaybes [(,) <$> a <*> b | (a, b) <- out] === [(dot q0 k, dot q1 k) | k <- ks]

  it "does not overflow on the largest possible K vectors" $
    P.sequence_
      [ catMaybes [(,) <$> a <*> b | (a, b) <- engineResults (Row KeyQuery 0 2) (P.map Just (beatsOf 8 (P.replicate 128 k))) (P.replicate 2 (P.replicate 64 q0 P.++ P.replicate 64 q1), [])]
          `shouldBe` [(128 * k * q0, 128 * k * q1)]
      | k <- [127, -127, 15, -113], q0 <- [127, -127], q1 <- [127, -127] ]

  it "rounds half up and saturates when scaling a row sum" $
    withMaxSuccess 500 $ forAll (choose (-(2 P.^ (31 :: Int)), 2 P.^ (31 :: Int) - 1)) $ \rowTotal ->
      forAll (choose (2 P.^ (15 :: Int), 2 P.^ (16 :: Int) - 1)) $ \m -> forAll (choose (0, 41 :: Int)) $ \n ->
        let exact = if n == 0 then rowTotal * m else (rowTotal * m + 2 P.^ (n - 1)) `div` 2 P.^ n
            limit = 2 P.^ (31 :: Int)
        in rescaled [rowTotal] m (toInteger n) === [P.max (-limit) (P.min (limit - 1) exact)]

  it "answers after the documented number of cycles" $ do
    -- simulate' puts two empty cycles before the first beat.
    let row = engineResults (Row KeyQuery 0 1) [Just 1] ([[1]], [[1]])
        one :: Signal System (Maybe (Signed 32))
        one = withClockResetEnable clockGen resetGen enableGen
          (rescaler (fromList (Nothing : Nothing : Just 1 : P.repeat Nothing)) 40000 3)
        firstResult = L.findIndex (/= Nothing)
    (firstResult [a | (a, _) <- row], firstResult (fmap toInteger <$> sampleN 20 one)) `shouldBe` (Just (2 + 13), Just (2 + 8))
