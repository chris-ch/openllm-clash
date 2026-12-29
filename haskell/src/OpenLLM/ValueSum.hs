-- | The weighted sum of V vectors for two query heads (steps 5 to 8 of "Attention" in
-- doc/qwen3-numerics.md).
module OpenLLM.ValueSum
  ( ValueBeat(..), valueSum, valueSumTop
  ) where

import Clash.Prelude
import OpenLLM.Arithmetic (flagDelay, divider, roundingShifter, saturated, sliceProduct, wideProduct)
import Data.Maybe (isJust)

-- | Half a V vector. The two halves of a position follow each other, with the same other fields.
data ValueBeat = ValueBeat
  { exponentials :: Vec 2 (Unsigned 18)  -- ^ U1.17, one for each query head
  , mantissa     :: Unsigned 11          -- ^ the scale is mantissa / 2^power
  , power        :: Signed 6             -- ^ -15 to 15
  , oldest       :: Bool                 -- ^ first position: start a new sum
  , newest       :: Bool                 -- ^ last position: the sum is complete after its second half
  , elements     :: BitVector 512        -- ^ 64 INT8 values, element 0 in the lowest bits
  } deriving (Generic, NFDataX, Show, Eq)

data State
  = Adding
  | Settling (Index 16)
  | Dividing (Index 2)
  | Reading (Index 128)
  | Finishing (Index 16)
  deriving (Generic, NFDataX, Show, Eq)

-- | One beat per cycle. When a sum is complete, its 128 elements appear one per cycle for both query heads,
-- in S16.16.
valueSum
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Maybe ValueBeat)
  -> ( Signal dom Bool                                        -- ^ ready: input is ignored otherwise
     , Signal dom (Maybe (Index 128, Vec 2 (Signed 32))) )
valueSum input = (ready, output)
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  ready = (== Adding) <$> state
  beat = mux ready input (pure Nothing)
  valid = isJust <$> beat

  -- The first half of a position has number 0.
  second :: Signal dom Bool
  second = register False (xor <$> second <*> valid)

  beatField :: NFDataX a => a -> (ValueBeat -> a) -> Signal dom a
  beatField emptyData f = pipe emptyData (maybe emptyData f <$> beat)

  -- Weight of the position, U9.17: round(exponential * mantissa, 16 + exponent). Ready after 8 cycles.
  weights :: Vec 2 (Signal dom (Signed 27))
  weights = map weight (sequenceA (beatField (repeat 0) exponentials))
   where
    weight e = roundingShifter (resize <$> (pipe 0 . pipe 0 . pipe 0) (unsignedProduct <$> pipe 0 e <*> pipe 0 m) :: Signal dom (Signed 33)) n
    unsignedProduct :: Unsigned 18 -> Unsigned 11 -> Signed 31
    unsignedProduct e v = mul (bitCoerce (0 :: Bit, e) :: Signed 19) (bitCoerce (0 :: Bit, v) :: Signed 12)
    m = beatField 0 mantissa
    n = pipe 0 . pipe 0 . pipe 0 $ (\x -> fromIntegral (16 + extend x :: Signed 8)) <$> pipe 0 (beatField 0 power) :: Signal dom (Unsigned 6)

  values :: Signal dom (Vec 64 (Signed 8))
  values = reverse . unpack <$> foldl (\s _ -> pipe 0 s) (beatField 0 elements) (repeat () :: Vec 7 ())

  -- Every multiplier keeps two sums that alternate, one for each half of the vector. They only move when a
  -- beat arrives, so `recent` and `older` always belong to different halves. Reading takes the first half from
  -- `older`, then moves once without a beat: adding zero swaps the halves.
  sumEnable = (||) <$> flagDelay d10 valid <*> register False ((== Reading 62) <$> state)
  sumStart = flagDelay d10 ((\b v -> v && maybe False oldest b) <$> beat <*> valid)

  sums :: Vec 2 (Vec 64 (Signal dom (Signed 48), Signal dom (Signed 48)))
  sums = map (\w -> map (sumPair (pipe 0 w)) (sequenceA (pipe (repeat 0) values))) weights
  sumPair w v = (recent, older)
   where
    term = pipe 0 (mul <$> w <*> v) :: Signal dom (Signed 35)
    recent = delayEn 0 sumEnable ((\new t o -> resize t + (if new then 0 else o)) <$> sumStart <*> term <*> older)
    older = delayEn 0 sumEnable recent

  -- Sum of the exponentials, counted once per position.
  divisors :: Vec 2 (Signal dom (Unsigned 31))
  divisors = map total (sequenceA (beatField (repeat 0) exponentials))
   where
    total e = s
     where s = pipe 0 ((\enable new x old -> if enable then extend x + (if new then 0 else old) else old)
                       <$> once <*> beatField False oldest <*> e <*> s)
    once = flagDelay d1 ((\v half -> v && not half) <$> valid <*> second)

  state :: Signal dom State
  state = register Adding (next <$> state <*> beat <*> second <*> quotient)
  next s b half divided = case s of
    Adding | Just ValueBeat{newest = True} <- b, half -> Settling 0
    Settling i | i == maxBound -> Dividing 0
               | otherwise     -> Settling (i + 1)
    Dividing 0 | Just _ <- divided -> Dividing 1
    Dividing _ | Just _ <- divided -> Reading 0
    Reading i | i == maxBound  -> Finishing 0
              | otherwise      -> Reading (i + 1)
    Finishing i | i == maxBound -> Adding
                | otherwise     -> Finishing (i + 1)
    _ -> s

  -- Normalise each divisor to 18 bits. It is at least 2^17, so the shift is never negative.
  shifts :: Vec 2 (Signal dom (Unsigned 6))
  shifts = map (pipe 0 . fmap (\d -> fromIntegral (13 - countLeadingZeros d))) divisors
  normal :: Vec 2 (Signal dom (Signed 20))
  normal = zipWith (\d n -> roundingShifter ((\x -> bitCoerce (0 :: Unsigned 3, x) :: Signed 34) <$> pipe 0 d) n) divisors shifts

  entering = (/=) <$> state <*> pipe Adding state
  quotient = divider (divisionRequest <$> state <*> entering <*> (normal !! (0 :: Index 2)) <*> (normal !! (1 :: Index 2)))
   where
    divisionRequest (Dividing h) True a b = Just (1 `shiftL` 35, fromIntegral (if h == 0 then a else b))
    divisionRequest _ _ _ _ = Nothing

  reciprocals :: Vec 2 (Signal dom (Signed 20))
  reciprocals = map reciprocalRegister (0 :> 1 :> Nil)
   where
    reciprocalRegister h = r
     where r = pipe 0 ((\s q old -> case (s, q) of { (Dividing i, Just v) | i == h -> fromIntegral v; _ -> old })
                       <$> state <*> quotient <*> r)

  -- Reading: 2 cycles to pick the element, 3 to shift, 6 to multiply and round.
  reading = (\case { Reading i -> Just i; _ -> Nothing }) <$> state
  index = (\case { Reading i -> i; _ -> 0 }) <$> state
  output = (\i v -> (, v) <$> i) <$> foldl (\s _ -> register Nothing s) reading (repeat () :: Vec 11 ())
                                          <*> bundle (zipWith3 outputStage sums shifts reciprocals)

  outputStage :: Vec 64 (Signal dom (Signed 48), Signal dom (Signed 48)) -> Signal dom (Unsigned 6) -> Signal dom (Signed 20) -> Signal dom (Signed 32)
  outputStage cells n r = pipe 0 (roundedResult <$> scaled)
   where
    olders = map snd cells
    place = (\i -> bitCoerce (fromIntegral i :: Unsigned 7)) <$> index :: Signal dom (Bit, Unsigned 3, Unsigned 3)
    -- First one of each 8, then one of the 8 that remain.
    eights = pipe (repeat 0) ((\(_, _, c) v -> map (!! c) (unconcat d8 v)) <$> place <*> bundle olders)
    picked = pipe 0 ((\(_, b, _) v -> v !! b) <$> pipe (0, 0, 0) place <*> eights) :: Signal dom (Signed 48)
    shifted = roundingShifter (resize <$> picked :: Signal dom (Signed 50)) n :: Signal dom (Signed 36)
    -- Three DSP slices: the lowest 17 bits, and two for the other 19.
    scaled = pipe 0 ((\h l -> (resize h `shiftL` 17) + resize l)
                     <$> (wideProduct 0 ((\v -> unpack (slice d35 d17 v)) <$> shifted :: Signal dom (Signed 19)) r :: Signal dom (Signed 39))
                     <*> pipe 0 (sliceProduct 2 ((\v -> unpack (0 ++# slice d16 d0 v)) <$> shifted :: Signal dom (Signed 18)) r)) :: Signal dom (Signed 56)
    roundedResult v = saturated ((resize v + (1 `shiftL` 18) :: Signed 58) `shiftR` 19)

{-# ANN valueSumTop
  (Synthesize
    { t_name   = "value_sum"
    , t_inputs = [ PortName "clk", PortName "rst", PortName "en", PortName "beat" ]
    , t_output = PortProduct "" [ PortName "ready", PortName "sums" ]
    }) #-}
{-# OPAQUE valueSumTop #-}
valueSumTop
  :: Clock System -> Reset System -> Enable System
  -> Signal System (Maybe ValueBeat)
  -> (Signal System Bool, Signal System (Maybe (Index 128, Vec 2 (Signed 32))))
valueSumTop = exposeClockResetEnable $ \input -> valueSum (register Nothing input)
