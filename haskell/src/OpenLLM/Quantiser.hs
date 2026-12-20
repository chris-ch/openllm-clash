-- | Converts a vector from S16.16 to INT8 with one scale ("Quantise a vector to INT8" in
-- doc/qwen3-numerics.md).
--
-- The scale depends on the largest value, so the vector is stored while it arrives and converted afterwards.
module OpenLLM.Quantiser
  ( Scale(..), quantiser, quantiserTop
  ) where

import Clash.Prelude
import OpenLLM.Arithmetic (flagDelay, divider, leadingZeros, roundingShifter)
import Data.Maybe (isJust)

-- | Elements stand for q * mantissa / 2^power.
data Scale = Scale
  { mantissa :: Unsigned 16
  , power    :: Signed 6
  } deriving (Generic, NFDataX, Show, Eq)

type Place = Index 1536  -- in groups of 4, for vectors of up to 6,144 elements

data State
  = Filling Place
  | Settling (Index 10)     -- the largest value is still in the pipeline
  | Scaling                 -- dividing for the mantissa
  | Inverting               -- dividing for its reciprocal
  | Converting Place
  | Finishing (Index 12)    -- the last values are still in the pipeline
  deriving (Generic, NFDataX, Show, Eq)

quantiser
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom Bool                                  -- ^ short mantissa: 11 bits for K and V, instead of 16
  -> Signal dom (Maybe (Vec 4 (Signed 32), Bool))     -- ^ four elements, and whether they are the last ones
  -> ( Signal dom Bool                                -- ^ ready: input is ignored otherwise
     , Signal dom (Maybe (Place, Vec 4 (Signed 8)))
     , Signal dom (Maybe Scale) )                     -- ^ once all elements have been delivered
quantiser short input = (ready, output, finished)
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  state :: Signal dom State
  state = register (Filling 0) (next <$> state <*> input <*> quotient <*> size)

  next s incoming divided n = case s of
    Filling i -> case incoming of
      Just (_, True)  -> Settling 0
      Just (_, False) -> Filling (i + 1)
      Nothing         -> s
    Settling i
      | i == maxBound -> Scaling
      | otherwise     -> Settling (i + 1)
    Scaling   -> maybe s (const Inverting) divided
    Inverting -> maybe s (const (Converting 0)) divided
    Converting i
      | i == n        -> Finishing 0
      | otherwise     -> Converting (i + 1)
    Finishing i
      | i == maxBound -> Filling 0
      | otherwise     -> Finishing (i + 1)

  ready = (\case { Filling _ -> True; _ -> False }) <$> state
  accepted = mux ready input (pure Nothing)
  place = (\case { Filling i -> i; Converting i -> i; _ -> 0 }) <$> state

  -- Place of the last group.
  size :: Signal dom Place
  size = pipe 0 ((\v i old -> maybe old (const i) v) <$> accepted <*> place <*> size)

  stored :: Signal dom (Vec 4 (Signed 32))
  stored = blockRam (replicate (SNat @1536) (repeat 0)) place ((\i v -> (,) i . fst <$> v) <$> place <*> accepted)

  -- Largest magnitude, at least 4.
  magnitudes = pipe (repeat 0) (maybe (repeat 0) (map magnitude . fst) <$> accepted) :: Signal dom (Vec 4 (Unsigned 32))
  pairs :: Signal dom (Vec 2 (Unsigned 32))
  pairs = pipe (repeat 0) ((\v -> zipWith max (takeI v) (dropI v)) <$> magnitudes)
  best = pipe 0 (fold @1 max <$> pairs)
  magnitude x = bitCoerce (if x < 0 then negate x else x) :: Unsigned 32  -- right for -2^31 too
  fresh = flagDelay d3 ((\s v -> s == Filling 0 && isJust v) <$> state <*> accepted)

  peak :: Signal dom (Unsigned 32)
  peak = pipe 4 ((\new b old -> max b (if new then 4 else old)) <$> fresh <*> best <*> peak)

  zeros :: Signal dom (Unsigned 5)
  zeros = pipe 0 (leadingZeros <$> peak)

  normal :: Signal dom (Unsigned 32)
  normal = pipe 0 (shiftL <$> peak <*> (fromIntegral <$> zeros))

  -- Dividend for the mantissa with the first exponent, and with that exponent minus 1.
  half = 127 `shiftL` 15 :: Unsigned 40
  dividendA = pipe 0 ((\s v -> (extend v `shiftL` (if s then 2 else 7)) + half) <$> short <*> normal)
  dividendB = pipe 0 ((\s v -> (extend v `shiftL` (if s then 1 else 6)) + half) <$> short <*> normal)

  tooLarge :: Signal dom Bool
  tooLarge = pipe False ((\s d -> d >= (127 `shiftL` (if s then 27 else 32))) <$> short <*> dividendA)

  dividend = pipe 0 (mux tooLarge dividendB dividendA)

  power' :: Signal dom (Signed 6)
  power' = pipe 0 ((\s z large -> (if s then -14 else -9) + fromIntegral z - (if large then 1 else 0))
                  <$> short <*> zeros <*> tooLarge)

  entering = (/=) <$> state <*> pipe (Filling 0) state
  quotient = divider (divisionRequest <$> state <*> entering <*> short <*> dividend <*> mantissa')
   where
    divisionRequest Scaling   True _ d _ = Just (d, 127 `shiftL` 16)
    divisionRequest Inverting True s _ m = Just (if s then 1 `shiftL` 26 else 1 `shiftL` 31, resize m)
    divisionRequest _ _ _ _ _ = Nothing

  mantissa' :: Signal dom (Unsigned 16)
  mantissa' = pipe 1 ((\s q old -> case (s, q) of { (Scaling, Just v) -> truncateB v; _ -> old })
                      <$> state <*> quotient <*> mantissa')

  reciprocal :: Signal dom (Signed 18)
  reciprocal = pipe 0 ((\s q old -> case (s, q) of { (Inverting, Just v) -> bitCoerce (truncateB v :: Unsigned 18); _ -> old })
                       <$> state <*> quotient <*> reciprocal)

  amount :: Signal dom (Unsigned 6)
  amount = pipe 0 ((\s e -> fromIntegral ((if s then 26 else 31) - extend e :: Signed 8)) <$> short <*> power')

  -- Converting: 1 cycle for the memory, 1 for its output register, 5 for the product, 3 for rounding, 1 for
  -- clipping.
  products = (traverse scaled . sequenceA) $ pipe (repeat 0) stored
  scaled x = pipe 0 (clippedValue <$> roundingShifter wide amount)
   where
    wide :: Signal dom (Signed 52)
    wide = resize <$> (pipe 0 . pipe 0 . pipe 0 . pipe 0) (mul <$> pipe 0 x <*> pipe 0 reciprocal :: Signal dom (Signed 50))
  clippedValue :: Signed 16 -> Signed 8
  clippedValue v = truncateB (max (-127) (min 127 v))

  converting = (\case { Converting i -> Just i; _ -> Nothing }) <$> state
  places = foldl (\s _ -> register Nothing s) converting (repeat () :: Vec 11 ())
  output = (\i v -> (, v) <$> i) <$> places <*> products

  finished = (\s m e -> if s == Finishing maxBound then Just (Scale m e) else Nothing) <$> state <*> mantissa' <*> power'

{-# ANN quantiserTop
  (Synthesize
    { t_name   = "quantiser"
    , t_inputs = [ PortName "clk", PortName "rst", PortName "en", PortName "short", PortName "values" ]
    , t_output = PortProduct "" [ PortName "ready", PortName "converted", PortName "scale" ]
    }) #-}
{-# OPAQUE quantiserTop #-}
quantiserTop
  :: Clock System -> Reset System -> Enable System
  -> Signal System Bool
  -> Signal System (Maybe (Vec 4 (Signed 32), Bool))
  -> (Signal System Bool, Signal System (Maybe (Place, Vec 4 (Signed 8))), Signal System (Maybe Scale))
quantiserTop = exposeClockResetEnable $ \short input -> quantiser (register False short) (register Nothing input)
