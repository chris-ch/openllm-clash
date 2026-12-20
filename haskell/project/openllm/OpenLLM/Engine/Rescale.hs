-- | Turns a row sum into S16.16: round(sum * mantissa, shift), see doc/qwen3-numerics.md.
module OpenLLM.Engine.Rescale
  ( rescale
  ) where

import Clash.Prelude

-- | Takes one row per cycle; the result appears 8 cycles later.
rescale
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Maybe (Signed 32))
  -> Signal dom (Unsigned 16)        -- ^ scale mantissa of the activations
  -> Signal dom (Unsigned 6)         -- ^ activation exponent minus matrix exponent, never negative
  -> Signal dom (Maybe (Signed 32))
rescale sums mantissa amount = result
 where
  hold :: NFDataX a => a -> Signal dom a -> Signal dom a
  hold = delay

  hold5 :: NFDataX a => a -> Signal dom a -> Signal dom a
  hold5 x = hold x . hold x . hold x . hold x . hold x

  a :: Signal dom (Signed 32)
  a = hold 0 (maybe 0 id <$> sums)

  b :: Signal dom (Signed 17)
  b = hold 0 ((\m -> bitCoerce (0 :: Bit, m)) <$> mantissa)

  -- Four registers, for the DSP slices to absorb.
  wide :: Signal dom (Signed 49)
  wide = hold 0 . hold 0 . hold 0 . hold 0 $ mul <$> a <*> b

  -- Doubling first makes a shift by 0 fall out of the same rounding step: ((2x >> n) + 1) >> 1.
  amount5 :: Signal dom (Unsigned 6)
  amount5 = hold5 0 amount

  coarse :: Signal dom (Signed 50)
  coarse = hold 0 ((\x n -> (extend x `shiftL` 1) `shiftR` fromIntegral (n .&. 56)) <$> wide <*> amount5)

  fine :: Signal dom (Signed 50)
  fine = hold 0 ((\x n -> x `shiftR` fromIntegral (n .&. 7)) <$> coarse <*> hold 0 amount5)

  rounded :: Signal dom (Signed 32)
  rounded = hold 0 ((\x -> saturate (add x (1 :: Signed 50) `shiftR` 1)) <$> fine)

  saturate :: Signed 51 -> Signed 32
  saturate x
    | x > extend (maxBound :: Signed 32) = maxBound
    | x < extend (minBound :: Signed 32) = minBound
    | otherwise = truncateB x

  arrived :: Signal dom Bool
  arrived = last (iterate d9 (register False) (maybe False (const True) <$> sums))

  result = (\ok x -> if ok then Just x else Nothing) <$> arrived <*> rounded
