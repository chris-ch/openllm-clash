-- | doc/qwen3-numerics.md in plain integers, for tests with random inputs.
module OpenLLM.Reference
  ( rounded, saturatedTo, quantised, exponential, weightedValues, attentionWeights, rmsnorm, silu, rotated
  ) where

import Data.Bits (shiftL, shiftR, (.&.))
import Prelude

rounded :: Integer -> Int -> Integer
rounded x n | n > 0 = (x + 1 `shiftL` (n - 1)) `shiftR` n
        | otherwise = x `shiftL` negate n

saturatedTo :: Int -> Integer -> Integer
saturatedTo bits = max (negate (1 `shiftL` (bits - 1))) . min (1 `shiftL` (bits - 1) - 1)

bitLength :: Integer -> Int
bitLength 0 = 0
bitLength x = 1 + bitLength (x `div` 2)

-- | Elements, mantissa and exponent, for a mantissa of the given number of bits.
quantised :: Int -> [Integer] -> ([Integer], Integer, Int)
quantised bits xs = ([max (-127) (min 127 (rounded (x * r) (bits + 15 - e))) | x <- xs], m, e)
 where
  peak = maximum (4 : map abs xs)
  e0 = bits + 7 - bitLength peak
  mantissa e' = (peak `shiftL` (e' + 16) + 127 `shiftL` 15) `div` (127 `shiftL` 16)
  e = if mantissa e0 >= 1 `shiftL` bits then e0 - 1 else e0
  m = mantissa e
  r = (1 `shiftL` (bits + 15)) `div` m

-- | Needs the table 2^-x.
exponential :: [Integer] -> Integer -> Integer
exponential table d = rounded (y0 - rounded ((y0 - y1) * rest) 10) (3 + fromInteger (t `shiftR` 18))
 where
  t = rounded (d * 94548) 14
  index = fromInteger ((t `shiftR` 10) .&. 255)
  rest = t .&. 1023
  y0 = table !! index
  y1 = table !! (index + 1)

-- | Steps 1 to 4 of "Attention": the exponentials for one query.
attentionWeights :: [Integer] -> ([Integer], Integer, Int) -> [([Integer], Integer, Int)] -> [Integer]
attentionWeights table (q, mq, eq) ks = map (exponential table . (maximum scores -)) scores
 where
  scores = [saturatedTo 32 (rounded (sum (zipWith (*) q k) * rounded (mq * 46341) 16 * mk) (eq + ek + 19)) | (k, mk, ek) <- ks]

-- | Steps 5 to 8, from one exponential for each V vector.
weightedValues :: [Integer] -> [([Integer], Integer, Int)] -> [Integer]
weightedValues es vs = [saturatedTo 32 (rounded (rounded total g * r) 19) | total <- totals]
 where
  ws = [min (1 `shiftL` 26 - 1) (rounded (e * mv) (16 + ev)) | (e, (_, mv, ev)) <- zip es vs]
  totals = foldr1 (zipWith (+)) [map (w *) v | (w, (v, _, _)) <- zip ws vs]
  divisor = sum es
  g = bitLength divisor - 18
  r = (1 `shiftL` 35) `div` rounded divisor g

-- | Needs the two tables of 1/sqrt(x), from 1 to 2 and from 2 to 4. Arguments: elements, weights.
rmsnorm :: ([Integer], [Integer]) -> [Integer] -> [Integer] -> [Integer]
rmsnorm (low, high) xs ws = [saturatedTo 32 (rounded (saturatedTo 32 (rounded (x * y) (8 + half)) * w) 29) | (x, w) <- zip xs ws]
 where
  n = length xs
  s = sum [rounded (x * x) 10 | x <- xs] + constant
  p = bitLength s - 22 - logarithm
  (constant, logarithm) = case n of { 128 -> (537, 7); 256 -> (1074, 8); 512 -> (2147, 9); 2048 -> (8590, 11); _ -> error "size of the norm" }
  odd' = p `mod` 2
  top = if bitLength s >= 19 then s `shiftR` (bitLength s - 19) else s `shiftL` (19 - bitLength s)
  index = fromInteger ((top `shiftR` 10) .&. 255)
  table = if odd' == 1 then low else high
  y0 = table !! index
  y = y0 - rounded ((y0 - table !! (index + 1)) * (top .&. 1023)) 10
  half = (p - 2 + odd') `div` 2

-- | Needs the table of x * sigmoid(x).
silu :: [Integer] -> Integer -> Integer
silu table x
  | x >= limit = saturatedTo 18 (rounded x 8)
  | x < negate limit = 0
  | otherwise = saturatedTo 18 (rounded (y0 * 4096 + (table !! (index + 1) - y0) * ((x + limit) .&. 4095)) 16)
 where
  limit = 16 * 65536
  index = fromInteger ((x + limit) `shiftR` 12)
  y0 = table !! index

-- | One pair of elements, with cos and sin.
rotated :: (Integer, Integer) -> (Integer, Integer) -> (Integer, Integer)
rotated (c, s) (a, b) = (saturatedTo 32 (rounded (a * c - b * s) 14), saturatedTo 32 (rounded (b * c + a * s) 14))
