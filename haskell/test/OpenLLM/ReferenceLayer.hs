-- | A complete layer in plain integers, put together from the steps of "OpenLLM.Reference", and its image in
-- DRAM (doc/qwen3-sizes.md).
module OpenLLM.ReferenceLayer
  ( Tables(..), MatrixData(..), Model(..), Scaled, Caches, runLayer, image, cacheImage, rotary, randomModel
  ) where

import Data.Bits (shiftL, (.&.), (.|.))
import Data.List (foldl', transpose)
import OpenLLM.Layer.Layout
import OpenLLM.Reference
import Prelude
import Test.QuickCheck (Gen, choose, vectorOf)

data Tables = Tables { roots :: ([Integer], [Integer]), curve, powers :: [Integer] }

-- | Rows of weights and group scales, as in the original model, and the exponent.
data MatrixData = MatrixData { matrixRows :: [([Integer], [Integer])], matrixExponent :: Int }

data Model = Model
  { attentionNorm, queryNorm, keyNorm, feedNorm :: [Integer]
  , matrixOf :: Matrix -> MatrixData
  }

type Scaled = ([Integer], Integer, Int)

-- | For each KV head, K and V of all positions so far.
type Caches = [([Scaled], [Scaled])]

chunks :: Int -> [a] -> [[a]]
chunks _ [] = []
chunks n xs = let (a, b) = splitAt n xs in a : chunks n b

-- | cos and sin of the 64 pairs at a position, S2.14.
rotary :: Int -> [(Integer, Integer)]
rotary p = [(fixed (cos a), fixed (sin a)) | i <- [0 .. 63 :: Int], let a = fromIntegral p * 1e6 ** (negate (fromIntegral i) / 64)]
 where fixed v = floor (v * 16384 + 0.5 :: Double)

-- | New K and V are added to the caches. The position is the length of the caches.
runLayer :: Tables -> Model -> Caches -> [Integer] -> (Caches, [Integer])
runLayer Tables{..} Model{..} caches x = (caches', zipWith add x' (multiply Down gated))
 where
  add a b = sat 32 (a + b)
  position = length (fst (head caches))
  multiply m (q, mantissa, e) =
    [ sat 32 (rnd (total * mantissa) (e - matrixExponent (matrixOf m)))
    | (ws, ss) <- matrixRows (matrixOf m)
    , let total = foldl' (+) 0 (zipWith (*) ss (map sum (chunks 32 (zipWith (*) ws q)))) ]
  turned v = let (as, bs) = unzip (zipWith rotate (rotary position) (uncurry zip (splitAt 64 v))) in as ++ bs
  normal = rmsnorm roots

  h = quantise 16 (normal x attentionNorm)
  qs = [quantise 16 (turned (normal q queryNorm)) | q <- chunks 128 (multiply Query h)]
  ks = [quantise 11 (turned (normal k keyNorm)) | k <- chunks 128 (multiply Key h)]
  vs = map (quantise 11) (chunks 128 (multiply Value h))
  caches' = [(a ++ [k], b ++ [v]) | ((a, b), k, v) <- zip3 caches ks vs]
  attention = [ weightedValues (attentionWeights powers q kc) vc
              | (pair, (kc, vc)) <- zip (chunks 2 qs) caches', q <- pair ]
  x' = zipWith add x (multiply Output (quantise 16 (concat attention)))
  h' = quantise 16 (normal x' feedNorm)
  gated = quantise 16 (zipWith (\g u -> sat 32 (rnd (silu curve g * u) 8)) (multiply Gate h') (multiply Up h'))

-- | Elements of the given width packed into beats, element 0 in the lowest bits.
beats :: Int -> [Integer] -> [Integer]
beats width xs = map (foldr (\v rest -> (rest `shiftL` width) .|. (v .&. (1 `shiftL` width - 1))) 0) (chunks (512 `div` width) xs)

-- | Puts element i + 64 after element i, so that the pairs of the rotary encoding are neighbours.
paired :: [a] -> [a]
paired = concatMap (concat . transpose . chunks 64) . chunks 128

-- | Beats of one layer and their addresses.
image :: Shape -> Int -> Model -> [(Int, Integer)]
image shape number Model{..} = concat
  [ part AttentionNorm (beats 32 attentionNorm)
  , part HeadNorms (beats 32 (paired queryNorm ++ paired keyNorm)
                    ++ beats 8 [fromIntegral (matrixExponent (matrixOf m)) | m <- [minBound .. maxBound]])
  , part FeedNorm (beats 32 feedNorm)
  , concat [ part (Weights m) (concat [beats 8 ss ++ beats 4 ws | (ws, ss) <- order m (matrixRows (matrixOf m))])
           | m <- [minBound .. maxBound] ] ]
 where
  part p = zip [layersAt + number * layerStride shape + offset shape p ..]
  order m = if m `elem` [Query, Key] then paired else id

-- | K and V of earlier positions, and cos and sin for the next ones.
cacheImage :: Shape -> Int -> Caches -> [(Int, Integer)]
cacheImage shape number caches = concat
  [ vectors keysAt (map (\(v, m, e) -> (paired v, m, e)) ks) keyScalesAt ++ vectors valuesAt vs valueScalesAt
  | (g, (ks, vs)) <- zip [0 ..] caches
  , let block = number * kvHeads shape + g
        vectors at ss scalesAt =
          zip [at + block * 16384 ..] (concat [beats 8 v | (v, _, _) <- ss])
          ++ zip [scalesAt + block * 256 ..] (beats 16 [m .|. ((fromIntegral e .&. 31) `shiftL` 11) | (_, m, e) <- ss]) ]
  ++ concat [ zip [rotaryAt + 4 * p ..] (beats 16 (concat [[c, s] | (c, s) <- rotary p])) | p <- [0 .. length (fst (head caches)) + 4] ]

-- | Random weights with exponents that keep all values at realistic sizes.
randomModel :: Shape -> Gen Model
randomModel shape = do
  matrices <- mapM matrix [minBound .. maxBound]
  Model <$> norm (modelSize shape) <*> norm 128 <*> norm 128 <*> norm (modelSize shape)
        <*> pure (\m -> matrices !! fromEnum m)
 where
  norm n = vectorOf n (choose (300000, 3000000))
  matrix m = do
    rs <- vectorOf (rows shape m) ((,) <$> vectorOf (columns shape m) (choose (-8, 7)) <*> vectorOf (columns shape m `div` 32) (choose (1, 255)))
    e <- choose (-14, -12)
    pure (MatrixData rs (if m == Down then e - 2 else e))
