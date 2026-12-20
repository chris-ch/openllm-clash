-- | Turns a row sum into S16.16: round(sum * mantissa, shift), see doc/qwen3-numerics.md.
module OpenLLM.Engine.Rescaler
  ( rescaler
  ) where

import Clash.Prelude
import Data.Maybe (fromMaybe, isJust)
import OpenLLM.Arithmetic (flagDelay, roundingShifter)

-- | Takes one row per cycle; the result appears 8 cycles later.
rescaler
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Maybe (Signed 32))
  -> Signal dom (Unsigned 16)        -- ^ scale mantissa of the activations
  -> Signal dom (Unsigned 6)         -- ^ activation exponent minus matrix exponent, never negative
  -> Signal dom (Maybe (Signed 32))
rescaler sums mantissa amount = (\ok x -> if ok then Just x else Nothing) <$> arrived <*> rounded
 where
  pipe4 :: (NFDataX a, Num a) => Signal dom a -> Signal dom a
  pipe4 = delay 0 . delay 0 . delay 0 . delay 0

  a :: Signal dom (Signed 32)
  a = delay 0 (fromMaybe 0 <$> sums)

  b :: Signal dom (Signed 17)
  b = delay 0 ((\m -> bitCoerce (0 :: Bit, m)) <$> mantissa)

  -- Four registers, for the DSP slices to absorb.
  wide :: Signal dom (Signed 51)
  wide = resize <$> pipe4 (mul <$> a <*> b :: Signal dom (Signed 49))

  rounded = roundingShifter wide (pipe4 (delay 0 amount))
  arrived = flagDelay d8 (isJust <$> sums)
