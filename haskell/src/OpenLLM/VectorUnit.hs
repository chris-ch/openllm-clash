-- | All element-wise work of a layer on S16.16 values: RMSNorm, SiLU with the gated product, the rotary
-- encoding and the residual addition (doc/qwen3-numerics.md). Four elements per cycle.
--
-- Each lane has a 32 x 19 multiplier, followed by a 32 x 32 multiplier and an adder:
--
-- > operation      first result u      output
-- > Measurement                        round(x * x, 10), only added up
-- > Normalisation  x * 1/sqrt(mean)    round(u * other, 29)
-- > Activation     SiLU(x), by table   round(u * other, 8)
-- > Rotation       partner * sin       round(x * cos -+ u, 14)
-- > Addition                           x + other
module OpenLLM.VectorUnit
  ( Operation(..), Size(..), Group(..), vectorUnit, vectorUnitTop, rootTable, siluTable
  ) where

import Clash.Prelude
import Data.Maybe (fromMaybe, isJust)
import OpenLLM.Arithmetic (flagDelay, delayLine, roundingShifter, saturated, wideProduct)
import qualified Prelude as P

-- | Number of elements of a normalised vector. 256 and 512 are for small test models.
data Size = Elements128 | Elements256 | Elements512 | Elements2048
  deriving (Generic, NFDataX, Show, Eq)

data Operation
  = Measurement Size  -- ^ first pass of RMSNorm: no output, 'other' is not used
  | Normalisation     -- ^ second pass of RMSNorm: 'other' is the weight, S12.20
  | Activation        -- ^ SiLU(values) * 'other'
  | Rotation          -- ^ values: a, b, a', b' with b = a + 64; 'other': cos, sin, cos', sin' in S2.14
  | Addition
  deriving (Generic, NFDataX, Show, Eq)

data Group = Group
  { operation :: Operation
  , values    :: Vec 4 (Signed 32)
  , other     :: Vec 4 (Signed 32)
  , final     :: Bool               -- ^ last group of a vector; 'Measurement' needs it, others pass it on
  } deriving (Generic, NFDataX, Show, Eq)

-- | 1/sqrt(m) in 17 fraction bits and the difference to the next entry: first for m from 1 to 2, then 2 to 4.
rootTable :: Vec 512 (Unsigned 18, Unsigned 9)
rootTable = $(
  let entry :: Double -> Int -> Integer
      entry from i = P.floor (2 P.** 17 / P.sqrt (from * (1 + P.fromIntegral i / 256)) + 0.5)
  in listToVecTH [ (P.fromInteger (entry f i), P.fromInteger (entry f i - entry f (i + 1))) :: (Unsigned 18, Unsigned 9)
                 | f <- [1, 2], i <- [0 .. 255] ])

-- | x * sigmoid(x) in S6.12 from -16 in steps of 1/16, and the difference to the next entry.
siluTable :: Vec 512 (Signed 18, Signed 10)
siluTable = $(
  let entry :: Int -> Integer
      entry i = let x = P.fromIntegral i / 16 - 16 :: Double in P.floor (x / (1 + P.exp (negate x)) * 4096 + 0.5)
  in listToVecTH [ (P.fromInteger (entry i), P.fromInteger (entry (i + 1) - entry i)) :: (Signed 18, Signed 10)
                 | i <- [0 .. 511] ])

-- | One group per cycle, of any operation; results come 18 cycles later in the same order. A 'Normalisation' uses
-- the last measured vector: wait until the unit is ready for it. The next vector may be measured as soon
-- as the last 'Normalisation' group is in.
vectorUnit
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Maybe Group)
  -> ( Signal dom Bool                                  -- ^ no measurement in progress
     , Signal dom (Maybe (Vec 4 (Signed 32), Bool)) )   -- ^ results, and whether they are the last of a vector
vectorUnit input = (ready, output)
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  -- A number at the end of a name is the cycle after the input.
  valid0 = isJust <$> input
  group1 = pipe (Group Addition (repeat 0) (repeat 0) False) (flip fromMaybe <$> input <*> group1)
  group9 = delayLine d8 (Group Addition (repeat 0) (repeat 0) False) group1
  op9 = operation <$> group9
  op10 = pipe Addition op9
  op14 = delayLine d4 Addition op10
  op16 = delayLine d2 Addition op14

  lanes :: Vec 4 (Signal dom (Signed 54))
  lanes = map lane (0 :> 1 :> 2 :> 3 :> Nil)

  lane :: Index 4 -> Signal dom (Signed 54)
  lane n = rounded17
   where
    odd' = testBit n 0
    partner = if odd' then n - 1 else n + 1
    cosine = if odd' then n - 1 else n
    sine = if odd' then n else n + 1

    -- First multiplier.
    wide1 = (\g -> values g !! (if operation g == Rotation then partner else n)) <$> group1
    small1 = (\g r -> if operation g == Rotation then truncateB (other g !! sine) else r) <$> group1 <*> root
    product6 = pipe 0 (wideProduct 0 wide1 small1) :: Signal dom (Signed 51)
    -- The shift can be down to -2, so it counts from there.
    unit9 = roundingShifter ((\p -> resize p `shiftL` 2) <$> product6 :: Signal dom (Signed 54)) amount :: Signal dom (Signed 32)

    activated9 = delayLine d1 0 (silu ((!! n) . values <$> group1))

    -- Second multiplier.
    a9 = firstFactor <$> op9 <*> unit9 <*> activated9 <*> ((!! n) . values <$> group9)
    firstFactor Normalisation u _ _ = u
    firstFactor Activation  _ s _ = resize s
    firstFactor _         _ _ x = x
    b9 = (\g -> case operation g of
      Measurement _ -> values g !! n
      Rotation    -> other g !! cosine
      Addition       -> 1
      _         -> other g !! n) <$> group9 :: Signal dom (Signed 32)
    -- 32 x 32 bits: four DSP slices.
    product15 = pipe 0 (pipe 0 ((\h l -> (resize h `shiftL` 17) + resize l)
      <$> (wideProduct 1 a9 ((\v -> unpack (slice d31 d17 v)) <$> b9 :: Signal dom (Signed 15)) :: Signal dom (Signed 47))
      <*> (wideProduct 2 a9 ((\v -> unpack (0 ++# slice d16 d0 v)) <$> b9 :: Signal dom (Signed 18)) :: Signal dom (Signed 50)))) :: Signal dom (Signed 64)

    -- The second term, with half of the last digit for rounding.
    second15 = pipe 0 (term <$> op14 <*> delayLine d8 0 product6 <*> delayLine d5 0 ((!! n) . other <$> group9)) :: Signal dom (Signed 53)
    term op p o = case op of
      Measurement _ -> 512
      Normalisation -> 1 `shiftL` 28
      Activation  -> 128
      Rotation    -> (if odd' then resize p else negate (resize p)) + 8192
      Addition       -> resize o

    total16 = pipe 0 ((\p s -> resize p + resize s) <$> product15 <*> second15) :: Signal dom (Signed 66)
    rounded17 = pipe 0 ((\op t -> case op of
      Measurement _ -> resize (t `shiftR` 10)
      Normalisation -> resize (t `shiftR` 29)
      Activation  -> resize (t `shiftR` 8)
      Rotation    -> resize (t `shiftR` 14)
      Addition       -> resize t) <$> op16 <*> total16)

  isMeasurement (Measurement _) = True
  isMeasurement _ = False

  measuring17 = (&&) <$> flagDelay d17 valid0 <*> pipe False (isMeasurement <$> op16)
  final17 = delayLine d8 False (final <$> group9)
  output = (\ok v l -> if ok then Just (v, l) else Nothing)
           <$> flagDelay d1 ((\v m -> v && not m) <$> flagDelay d17 valid0 <*> measuring17)
           <*> pipe (repeat 0) (map saturated <$> bundle lanes)
           <*> pipe False final17

  -- Sum of the squares, U42.22, starting from epsilon times the number of elements.
  pairs18 = pipe (repeat 0) (map pair . unconcat d2 <$> bundle lanes) :: Signal dom (Vec 2 (Unsigned 64))
  pair squares = extend (bitCoerce (sum squares) :: Unsigned 54)
  four19 = pipe 0 (sum <$> pairs18)
  measuring19 = flagDelay d2 measuring17
  last19 = flagDelay d2 ((&&) <$> measuring17 <*> final17)
  size19 = delayLine d3 Elements128 ((\case { Measurement s -> s; _ -> Elements128 }) <$> op16)
  first19 = register True ((\enable l old -> if enable then l else old) <$> measuring19 <*> last19 <*> first19)
  sum20 :: Signal dom (Unsigned 64)
  sum20 = pipe 0 ((\enable new size x old -> if not enable then old else x + (if new then epsilon size else old))
                  <$> measuring19 <*> first19 <*> size19 <*> four19 <*> sum20)
  epsilon Elements128 = 537
  epsilon Elements256 = 1074
  epsilon Elements512 = 2147
  epsilon Elements2048 = 8590

  -- Its length gives the power of two, its leading bits the place in the table.
  -- Leading zeros are counted within each byte first, because counting over 64 bits takes too long.
  bytes21 = pipe (repeat (0, False)) (map (\b -> (truncateB (fromIntegral (countLeadingZeros b) :: Unsigned 4), b /= 0))
                                      . byteVector <$> sum20) :: Signal dom (Vec 8 (Unsigned 3, Bool))
  byteVector v = unpack (pack v) :: Vec 8 (BitVector 8)
  zeros22 = pipe 0 ((\bytes -> bitCoerce (foldr (\(i, (n, used)) rest -> if used then (i, n) else rest) (0 :: Unsigned 3, 0 :: Unsigned 3)
                                          (zip (iterateI (+ 1) 0) (bytes :: Vec 8 (Unsigned 3, Bool))))) <$> bytes21) :: Signal dom (Unsigned 6)
  coarse23 = pipe 0 ((\s z -> s `shiftL` fromIntegral (z .&. 56)) <$> delayLine d2 0 sum20 <*> zeros22)
  leading24 = pipe 0 ((\s z -> truncateB ((s `shiftL` fromIntegral (z .&. 7)) `shiftR` 45)) <$> coarse23 <*> pipe 0 zeros22) :: Signal dom (Unsigned 18)
  power23 = pipe 0 ((\z size -> 42 - bitCoerce (0 :: Bit, z) - logarithm size) <$> zeros22 <*> delayLine d3 Elements128 size19) :: Signal dom (Signed 7)
  logarithm = \case { Elements128 -> 7; Elements256 -> 8; Elements512 -> 9; Elements2048 -> 11 }
  power24 = pipe 0 power23
  entry26 = pipe (0, 0) (rom rootTable ((\p l -> bitCoerce (not (testBit p 0), truncateB (l `shiftR` 10) :: Unsigned 8) :: Unsigned 9) <$> power24 <*> leading24))
  rest26 = delayLine d2 0 ((\l -> truncateB l :: Unsigned 10) <$> leading24)
  step28 = pipe 0 ((\p -> truncateB ((p + 512) `shiftR` 10)) <$> pipe 0 (mul . snd <$> entry26 <*> rest26)) :: Signal dom (Unsigned 9)
  measured28 = flagDelay d9 last19
  root :: Signal dom (Signed 19)
  root = pipe 0 ((\enable (y, _) s old -> if enable then bitCoerce (0 :: Bit, y - resize s) else old)
                 <$> measured28 <*> delayLine d2 (0, 0) entry26 <*> step28 <*> root)
  -- 10 + (power - 2 + odd) / 2
  amount :: Signal dom (Unsigned 6)
  amount = pipe 0 ((\enable p old -> if enable then fromIntegral ((p + 19) `shiftR` 1) else old) <$> measured28 <*> delayLine d4 0 power24 <*> amount)

  ready = register True ((\g done old -> case g of { Just Group{operation = Measurement _} -> False; _ -> old || done })
                         <$> input <*> measured28 <*> ready)

-- | SiLU from S16.16 to S10.8, 7 cycles.
silu :: forall dom. HiddenClockResetEnable dom => Signal dom (Signed 32) -> Signal dom (Signed 18)
silu x = delay 0 (mux (delayLine d5 False (delay False beyond)) large curve)
 where
  beyond = (>= 1048576) <$> x
  large = delayLine d5 0 (delay 0 ((\v -> saturated ((resize v + 128 :: Signed 33) `shiftR` 8)) <$> x))
  place = delay 0 ((\v -> if v < -1048576 then 0 else truncateB (bitCoerce (v + 1048576) :: Unsigned 32)) <$> x) :: Signal dom (Unsigned 21)
  entry = delay (0, 0) (rom siluTable ((\p -> truncateB (p `shiftR` 12) :: Unsigned 9) <$> place))
  rest = delayLine d2 0 ((\p -> bitCoerce (0 :: Bit, truncateB p :: Unsigned 12)) <$> place) :: Signal dom (Signed 13)
  step = delayLine d2 0 (mul . snd <$> entry <*> rest) :: Signal dom (Signed 23)
  curve = delay 0 ((\y s -> resize (((resize y `shiftL` 12) + resize s + 32768 :: Signed 32) `shiftR` 16)) <$> delayLine d2 0 (fst <$> entry) <*> step)

-- | For measuring area and speed.
{-# ANN vectorUnitTop
  (Synthesize
    { t_name   = "vector_unit"
    , t_inputs = [ PortName "clk", PortName "rst", PortName "en", PortName "group" ]
    , t_output = PortProduct "" [ PortName "ready", PortName "results" ]
    }) #-}
{-# OPAQUE vectorUnitTop #-}
vectorUnitTop
  :: Clock System -> Reset System -> Enable System
  -> Signal System (Maybe Group)
  -> (Signal System Bool, Signal System (Maybe (Vec 4 (Signed 32), Bool)))
vectorUnitTop = exposeClockResetEnable $ \input -> vectorUnit (register Nothing input)
