-- | The complete model in plain integers, put together from the steps of "OpenLLM.Reference", and its image in
-- DRAM (doc/qwen3-sizes.md).
module OpenLLM.ReferenceModel
  ( Tables(..), MatrixData(..), Layer(..), Model(..), Scaled, Caches, modelResult, image, cacheImage, rotary, randomModel
  ) where

import Data.Bits (shiftL, (.&.), (.|.))
import Data.List (foldl', mapAccumL, sortOn, transpose)
import OpenLLM.Transformer.Layout
import OpenLLM.Reference
import Prelude
import Test.QuickCheck (Gen, choose, vectorOf)

data Tables = Tables { roots :: ([Integer], [Integer]), curve, powers :: [Integer] }

-- | Rows of weights and group scales, as in the original model, and the exponent.
data MatrixData = MatrixData { matrixRows :: [([Integer], [Integer])], matrixExponent :: Int }

data Layer = Layer
  { attentionNorm, queryNorm, keyNorm, feedNorm :: [Integer]
  , matrixOf :: Matrix -> MatrixData
  }

data Model = Model { embedding :: MatrixData, finalNorm :: [Integer], modelLayers :: [Layer] }

type Scaled = ([Integer], Integer, Int)

-- | For each KV head, K and V of all positions so far.
type Caches = [([Scaled], [Scaled])]

chunks :: Int -> [a] -> [[a]]
chunks _ [] = []
chunks n xs = let (a, b) = splitAt n xs in a : chunks n b

-- | All KV heads have the same number of positions.
earlierPositions :: Caches -> Int
earlierPositions = maximum . map (length . fst)

-- | cos and sin of the 64 pairs at a position, S2.14.
rotary :: Int -> [(Integer, Integer)]
rotary p = [(fixed (cos a), fixed (sin a)) | i <- [0 .. 63 :: Int], let a = fromIntegral p * 1e6 ** (negate (fromIntegral i) / 64)]
 where fixed v = floor (v * 16384 + 0.5 :: Double)

-- | One token. New K and V are added to the caches of each layer. The 20 best candidates: token and logit.
modelResult :: Tables -> Model -> [Caches] -> Int -> ([Caches], [(Int, Integer)])
modelResult tables Model{..} caches token = (caches', take 20 (sortOn (negate . snd) (zip [0 ..] logits)))
 where
  (weights, scales) = matrixRows embedding !! token
  x0 = [rounded (w * s) (negate (matrixExponent embedding) - 16) | (w, s) <- zip weights (concatMap (replicate 32) scales)]
  (x, caches') = mapAccumL (\v (layer, c) -> let (c', v') = layerResult tables layer c v in (v', c')) x0 (zip modelLayers caches)
  logits = product' 8 embedding (quantised 16 (rmsnorm (roots tables) x finalNorm))

-- | Matrix times an INT8 vector, with the given number of fraction bits.
product' :: Int -> MatrixData -> Scaled -> [Integer]
product' fraction MatrixData{..} (q, mantissa, e) =
  [ saturatedTo (16 + fraction) (rounded (total * mantissa) (e - matrixExponent + 16 - fraction))
  | (ws, ss) <- matrixRows
  , let total = foldl' (+) 0 (zipWith (*) ss (map sum (chunks 32 (zipWith (*) ws q)))) ]

-- | New K and V are added to the caches. The position is the length of the caches.
layerResult :: Tables -> Layer -> Caches -> [Integer] -> (Caches, [Integer])
layerResult Tables{..} Layer{..} caches x = (caches', zipWith saturatedSum x' (matrixProduct Down gated))
 where
  saturatedSum a b = saturatedTo 32 (a + b)
  position = earlierPositions caches
  matrixProduct m = product' 16 (matrixOf m)
  turned v = let (as, bs) = unzip (zipWith rotated (rotary position) (uncurry zip (splitAt 64 v))) in as ++ bs
  normal = rmsnorm roots

  h = quantised 16 (normal x attentionNorm)
  qs = [quantised 16 (turned (normal q queryNorm)) | q <- chunks 128 (matrixProduct Query h)]
  ks = [quantised 11 (turned (normal k keyNorm)) | k <- chunks 128 (matrixProduct Key h)]
  vs = map (quantised 11) (chunks 128 (matrixProduct Value h))
  caches' = [(a ++ [k], b ++ [v]) | ((a, b), k, v) <- zip3 caches ks vs]
  attention = [ weightedValues (attentionWeights powers q kc) vc
              | (pair, (kc, vc)) <- zip (chunks 2 qs) caches', q <- pair ]
  x' = zipWith saturatedSum x (matrixProduct Output (quantised 16 (concat attention)))
  h' = quantised 16 (normal x' feedNorm)
  gated = quantised 16 (zipWith (\g u -> saturatedTo 32 (rounded (silu curve g * u) 8)) (matrixProduct Gate h') (matrixProduct Up h'))

-- | Elements of the given width packed into beats, element 0 in the lowest bits.
beats :: Int -> [Integer] -> [Integer]
beats width xs = map (foldr (\v rest -> (rest `shiftL` width) .|. (v .&. (1 `shiftL` width - 1))) 0) (chunks (512 `div` width) xs)

-- | Puts element i + 64 after element i, so that the pairs of the rotary encoding are neighbours.
paired :: [a] -> [a]
paired = concatMap (concat . transpose . chunks 64) . chunks 128

-- | Beats of the model and their addresses.
image :: Shape -> Model -> [(Int, Integer)]
image shape Model{..} = concat
  (zip [embeddingAt ..] (matrixImage (matrixRows embedding)) : zip [finalNormAt ..] (beats 32 finalNorm)
   : [(headerAt, fromIntegral (matrixExponent embedding) .&. 255)] : zipWith (layerImage shape) [0 ..] modelLayers)

matrixImage :: [([Integer], [Integer])] -> [Integer]
matrixImage rs = concat [beats 8 ss ++ beats 4 ws | (ws, ss) <- rs]

layerImage :: Shape -> Int -> Layer -> [(Int, Integer)]
layerImage shape number Layer{..} = concat
  [ part AttentionNorm (beats 32 attentionNorm)
  , part HeadNorms (beats 32 (paired queryNorm ++ paired keyNorm)
                    ++ beats 8 [fromIntegral (matrixExponent (matrixOf m)) | m <- layerMatrices])
  , part FeedNorm (beats 32 feedNorm)
  , concat [ part (Weights m) (matrixImage (order m (matrixRows (matrixOf m)))) | m <- layerMatrices ] ]
 where
  part p = zip [layersAt + number * layerStride shape + offset shape p ..]
  order m = if m `elem` [Query, Key] then paired else id

-- | K and V of earlier positions in one layer, and cos and sin for the next ones.
cacheImage :: Shape -> Int -> Caches -> [(Int, Integer)]
cacheImage shape number caches = concat
  [ vectors keysAt (map (\(v, m, e) -> (paired v, m, e)) ks) keyScalesAt ++ vectors valuesAt vs valueScalesAt
  | (g, (ks, vs)) <- zip [0 ..] caches
  , let block = number * kvHeads shape + g
        vectors at ss scalesAt =
          zip [at + block * 16384 ..] (concat [beats 8 v | (v, _, _) <- ss])
          ++ zip [scalesAt + block * 256 ..] (beats 16 [m .|. ((fromIntegral e .&. 31) `shiftL` 11) | (_, m, e) <- ss]) ]
  ++ concat [ zip [rotaryAt + 4 * p ..] (beats 16 (concat [[c, s] | (c, s) <- rotary p])) | p <- [0 .. earlierPositions caches + 4] ]

-- | Random weights with exponents that keep all values at realistic sizes.
randomModel :: Shape -> Int -> Gen Model
randomModel shape count = do
  MatrixData rs _ <- randomMatrix shape Embedding
  Model (MatrixData rs (-10)) <$> randomNorm (modelSize shape) <*> vectorOf count (randomLayer shape)

randomNorm :: Int -> Gen [Integer]
randomNorm n = vectorOf n (choose (300000, 3000000))

randomMatrix :: Shape -> Matrix -> Gen MatrixData
randomMatrix shape m = do
  rs <- vectorOf (rows shape m) ((,) <$> vectorOf (columns shape m) (choose (-8, 7)) <*> vectorOf (columns shape m `div` 32) (choose (1, 255)))
  e <- choose (-14, -12)
  pure (MatrixData rs (if m == Down then e - 2 else e))

randomLayer :: Shape -> Gen Layer
randomLayer shape = do
  matrices <- mapM (randomMatrix shape) layerMatrices
  Layer <$> norm (modelSize shape) <*> norm 128 <*> norm 128 <*> norm (modelSize shape)
        <*> pure (\m -> matrices !! fromEnum m)
 where norm = randomNorm
