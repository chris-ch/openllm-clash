-- | exp(-distance) from a table, as in step 3 and 4 of "Attention" in doc/qwen3-numerics.md.
module OpenLLM.Exponential
  ( exponential, powers, differences
  ) where

import Clash.Prelude
import OpenLLM.Arithmetic (roundingShifter)
import qualified Prelude as P

-- | 2^(-i/256) with 20 fraction bits.
powers :: Vec 256 (Unsigned 21)
powers = $(listToVecTH [ P.floor (2 P.** (20 - P.fromIntegral i / 256) + 0.5 :: Double) :: Unsigned 21 | i <- [0 .. 255 :: Int] ])

-- | How much each entry is above the next one.
differences :: Vec 256 (Unsigned 12)
differences = $(listToVecTH
  [ P.fromIntegral (entry i - entry (i + 1)) :: Unsigned 12
  | let entry n = P.floor (2 P.** (20 - P.fromIntegral n / 256) + 0.5 :: Double) :: Int, i <- [0 .. 255 :: Int] ])

-- | Distance in S16.16, below 16; result U1.17. Takes one value per cycle and answers 13 cycles later.
-- From a distance of 12.5 the result is 0, so larger distances can be clipped to the largest input.
exponential
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Unsigned 20)
  -> Signal dom (Unsigned 18)
exponential distance = (\v -> truncateB (bitCoerce v :: Unsigned 19)) <$> result
 where
  pipe3 :: (NFDataX a, Num a) => Signal dom a -> Signal dom a
  pipe3 = delay 0 . delay 0 . delay 0

  product1 :: Signal dom (Unsigned 37)
  product1 = delay 0 . delay 0 $ mul <$> delay 0 distance <*> pure (94548 :: Unsigned 17)

  -- distance * log2(e): 5 integer bits, 8 index bits, 10 bits for the interpolation.
  power :: Signal dom (Unsigned 23)
  power = delay 0 ((\p -> truncateB ((p + 8192) `shiftR` 14)) <$> product1)

  index = (\p -> truncateB (p `shiftR` 10) :: Unsigned 8) <$> power
  entry = delay 0 (rom powers index)
  difference = delay 0 (rom differences index)

  step :: Signal dom (Unsigned 22)
  step = delay 0 . delay 0 $ mul <$> delay 0 difference <*> pipe3 ((\p -> truncateB p :: Unsigned 10) <$> power)

  mantissa :: Signal dom (Signed 24)
  mantissa = delay 0 ((\y s -> fromIntegral (y - truncateB ((s + 512) `shiftR` 10)))
                      <$> pipe3 entry <*> step)

  amount :: Signal dom (Unsigned 6)
  amount = (pipe3 . pipe3) ((\p -> 3 + resize (p `shiftR` 18)) <$> power)

  result :: Signal dom (Signed 19)
  result = roundingShifter mantissa amount
