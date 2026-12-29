-- | Small pipelined building blocks with the rounding rules of doc/qwen3-numerics.md.
module OpenLLM.Arithmetic
  ( saturated, leadingZeros, roundingShifter, divider, flagDelay, delayLine, sliceProduct, wideProduct
  ) where

import Clash.Annotations.SynthesisAttributes (Attr(IntegerAttr, StringAttr), annotate)
import Clash.Prelude

-- | Clip to a narrower format.
saturated :: forall a b. (KnownNat a, KnownNat b) => Signed a -> Signed b
saturated x
  | resize kept == x = kept
  | x < 0            = minBound
  | otherwise        = maxBound
 where kept = resize x

-- | Leading zeros of 32 bits, counted within each byte first. 'countLeadingZeros' becomes one long chain of
-- logic, which is too slow. The result for 0 is 31.
leadingZeros :: Unsigned 32 -> Unsigned 5
leadingZeros x = bitCoerce (foldr (\(i, b) rest -> if b /= 0 then (i, inByte b) else rest) (3 :: Unsigned 2, 7) (zip (0 :> 1 :> 2 :> 3 :> Nil) bytes))
 where
  bytes = bitCoerce x :: Vec 4 (BitVector 8)
  inByte :: BitVector 8 -> Unsigned 3
  inByte b = fromIntegral (countLeadingZeros b)

-- | Delay a flag, for matching the latency of a pipeline.
flagDelay :: HiddenClockResetEnable dom => SNat n -> Signal dom Bool -> Signal dom Bool
flagDelay n flag = foldl (\s _ -> register False s) flag (replicate n ())

-- | Delay any value by n cycles. Without a reset, so that it fits in shift registers made of LUTs.
delayLine :: (HiddenClockResetEnable dom, NFDataX a) => SNat n -> a -> Signal dom a -> Signal dom a
delayLine n initial value = foldl (\s _ -> delay initial s) value (replicate n ())

-- | A product that fits in one DSP slice (at most 27 x 18 bits), 3 cycles later. The number tells the parts of a larger
-- product apart: each part gets its own copy of the inputs, which Vivado may not merge.
sliceProduct
  :: forall a b dom. (HiddenClockResetEnable dom, KnownNat a, KnownNat b, KnownNat (a + b))
  => Integer -> Signal dom (Signed a) -> Signal dom (Signed b) -> Signal dom (Signed (a + b))
sliceProduct part x y = delay 0 (delay 0 (mul <$> delay 0 (own x) <*> delay 0 (own y)))
 where
  own :: Signal dom (Signed n) -> Signal dom (Signed n)
  own = annotate (StringAttr "dont_touch" "yes" :> IntegerAttr "part" part :> Nil)

-- | A product that needs two DSP slices, 4 cycles later: at most 35 x 27 bits.
--
-- Do not leave the splitting to Vivado, that is, do not write a wide 'mul' with registers after it. Vivado 2025.2 passes
-- one input from slice to slice and can lose a register on the way. Then parts of different numbers are added, which no
-- simulation of the Verilog and no timing report shows. See "First run on a real board" in doc/qwen3-results.md.
wideProduct
  :: forall a b dom. ( HiddenClockResetEnable dom, KnownNat a, KnownNat b
                    , KnownNat (a + b), KnownNat (a + 17), KnownNat (a + 17 + b), KnownNat (18 + b) )
  => Integer -> Signal dom (Signed (a + 17)) -> Signal dom (Signed b) -> Signal dom (Signed (a + 17 + b))
wideProduct part x y = delay 0 ((\h l -> (resize h `shiftL` 17) + resize l) <$> upper <*> lower)
 where
  upper = sliceProduct (2 * part) (upperPart <$> x) y :: Signal dom (Signed (a + b))
  lower = sliceProduct (2 * part + 1) (lowerPart <$> x) y :: Signal dom (Signed (18 + b))
  upperPart v = unpack (fst (split v :: (BitVector a, BitVector 17))) :: Signed a
  lowerPart v = unpack (0 ++# snd (split v :: (BitVector a, BitVector 17))) :: Signed 18

-- | round(x, n), that is (x + 2^(n-1)) >> n, then saturated. Takes 3 cycles. The type of x must have two
-- bits more than its largest value needs.
roundingShifter
  :: forall a b dom. (HiddenClockResetEnable dom, KnownNat a, KnownNat b)
  => Signal dom (Signed a)
  -> Signal dom (Unsigned 6)
  -> Signal dom (Signed b)
roundingShifter x n = delay 0 ((\v -> saturated ((v + 1) `shiftR` 1)) <$> fine)
 where
  -- Doubling first makes a shift by 0 fall out of the same rounding step: ((2x >> n) + 1) >> 1.
  coarse, fine :: Signal dom (Signed a)
  coarse = delay 0 ((\v s -> (v `shiftL` 1) `shiftR` fromIntegral (s .&. 56)) <$> x <*> n)
  fine = delay 0 ((\v s -> v `shiftR` fromIntegral (s .&. 7)) <$> coarse <*> delay 0 n)

-- | Unsigned division, rounded down, one quotient bit per cycle. The quotient must fit in 19 bits, and the
-- next division must wait for the result, which appears 20 cycles after the request.
divider
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Maybe (Unsigned 40, Unsigned 24))
  -> Signal dom (Maybe (Unsigned 19))
divider request = (\n (_, q, _) -> if n == 1 then Just q else Nothing) <$> remaining <*> work
 where
  remaining :: Signal dom (Unsigned 5)
  remaining = register 0 (count <$> request <*> remaining)
  count (Just _) _ = 20
  count Nothing  n = if n == 0 then 0 else n - 1

  work :: Signal dom (Unsigned 25, Unsigned 19, Unsigned 24)
  work = delay (0, 0, 1) (step <$> request <*> remaining <*> work)

  step (Just (top, bottom)) _ _ = (resize (top `shiftR` 19), truncateB top, bottom)
  step Nothing n (rest, bits, bottom)
    | n <= 1 = (rest, bits, bottom)
    | enough = (truncateB (grown - extend bottom), shifted .|. 1, bottom)
    | otherwise = (truncateB grown, shifted, bottom)
   where
    grown = (extend rest `shiftL` 1) .|. (if msb bits == 1 then 1 else 0) :: Unsigned 26
    enough = grown >= extend bottom
    shifted = bits `shiftL` 1
