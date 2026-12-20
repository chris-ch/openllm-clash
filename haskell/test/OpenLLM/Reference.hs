-- | doc/qwen3-numerics.md in plain integers, for tests with random inputs.
module OpenLLM.Reference (rnd, sat, quantise, exponential, weightedValues, attentionWeights) where

import Data.Bits (shiftL, shiftR, (.&.))
import Prelude

rnd :: Integer -> Int -> Integer
rnd x n | n > 0 = (x + 1 `shiftL` (n - 1)) `shiftR` n
        | otherwise = x `shiftL` negate n

sat :: Int -> Integer -> Integer
sat bits = max (negate (1 `shiftL` (bits - 1))) . min (1 `shiftL` (bits - 1) - 1)

len :: Integer -> Int
len 0 = 0
len x = 1 + len (x `div` 2)

-- | Elements, mantissa and exponent, for a mantissa of the given number of bits.
quantise :: Int -> [Integer] -> ([Integer], Integer, Int)
quantise bits xs = ([max (-127) (min 127 (rnd (x * r) (bits + 15 - e))) | x <- xs], m, e)
 where
  peak = maximum (4 : map abs xs)
  e0 = bits + 7 - len peak
  mantissa e' = (peak `shiftL` (e' + 16) + 127 `shiftL` 15) `div` (127 `shiftL` 16)
  e = if mantissa e0 >= 1 `shiftL` bits then e0 - 1 else e0
  m = mantissa e
  r = (1 `shiftL` (bits + 15)) `div` m

-- | Needs the table 2^-x.
exponential :: [Integer] -> Integer -> Integer
exponential table d = rnd (y0 - rnd ((y0 - y1) * rest) 10) (3 + fromInteger (t `shiftR` 18))
 where
  t = rnd (d * 94548) 14
  index = fromInteger ((t `shiftR` 10) .&. 255)
  rest = t .&. 1023
  y0 = table !! index
  y1 = table !! (index + 1)

-- | Steps 1 to 4 of "Attention": the exponentials for one query.
attentionWeights :: [Integer] -> ([Integer], Integer, Int) -> [([Integer], Integer, Int)] -> [Integer]
attentionWeights table (q, mq, eq) ks = map (exponential table . (maximum scores -)) scores
 where
  scores = [sat 32 (rnd (sum (zipWith (*) q k) * rnd (mq * 46341) 16 * mk) (eq + ek + 19)) | (k, mk, ek) <- ks]

-- | Steps 5 to 8, from one exponential for each V vector.
weightedValues :: [Integer] -> [([Integer], Integer, Int)] -> [Integer]
weightedValues es vs = [sat 32 (rnd (rnd total g * r) 19) | total <- totals]
 where
  ws = [min (1 `shiftL` 26 - 1) (rnd (e * mv) (16 + ev)) | (e, (_, mv, ev)) <- zip es vs]
  totals = foldr1 (zipWith (+)) [map (w *) v | (w, (v, _, _)) <- zip ws vs]
  divisor = sum es
  g = len divisor - 18
  r = (1 `shiftL` 35) `div` rnd divisor g
