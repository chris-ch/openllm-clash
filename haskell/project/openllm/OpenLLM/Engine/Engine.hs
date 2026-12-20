-- | The shared engine: multiplies rows arriving from DRAM by INT8 vectors held on chip.
--
-- One 512-bit beat per cycle, in one of two modes:
--
-- * 'Weights': a row is 1 or 3 beats of group scales, then 16 or 48 beats of 128 weights.
-- * 'KeyQuery': a K vector is 2 beats of 64 INT8 values, used by two query heads at once.
--
-- Element 0 is in the lowest bits of a beat. @positions@ is the number of token positions that share
-- each beat.
module OpenLLM.Engine.Engine
  ( Mode(..), Row(..), Beat, engine, engineTop
  ) where

import Clash.Prelude
import Data.Maybe (fromMaybe)
import OpenLLM.Engine.Lane (Control(..), idle, lane)
import OpenLLM.Engine.Rescaler (rescaler)

data Mode = Weights | KeyQuery
  deriving (Generic, NFDataX, Show, Eq)

-- | The shape of the rows being processed. Must not change while a row is in progress.
data Row = Row
  { mode       :: Mode
  , scaleBeats :: Unsigned 2
  , dataBeats  :: Unsigned 6  -- ^ at least 1
  } deriving (Generic, NFDataX, Show, Eq)

type Beat = BitVector 512

elements :: forall n b. (KnownNat n, KnownNat b) => BitVector (n * b) -> Vec n (BitVector b)
elements = reverse . unpack

-- | For each position, the two sums are the two query heads in 'KeyQuery' mode. In 'Weights' mode only
-- the first one counts. Results appear 11 cycles after the last beat of a row.
engine
  :: forall positions dom. HiddenClockResetEnable dom
  => Signal dom Row
  -> Signal dom (Maybe Beat)
  -> Vec positions (Signal dom (Vec 128 (Signed 8)))
     -- ^ read data, one cycle after the address. In 'KeyQuery' mode: 64 elements of each query head.
  -> ( Signal dom (Unsigned 6)       -- ^ read address for the vectors
     , Vec positions (Signal dom (Maybe (Signed 32)), Signal dom (Maybe (Signed 32))) )
engine row beats vectors = (dataCount, map position vectors)
 where
  counts :: Signal dom (Unsigned 2, Unsigned 6)
  counts = register (0, 0) (next <$> row <*> beats <*> counts)

  next _ Nothing now = now
  next Row{scaleBeats, dataBeats} (Just _) (s, n)
    | s < scaleBeats     = (s + 1, n)
    | n == dataBeats - 1 = (0, 0)
    | otherwise          = (s, n + 1)

  dataCount = snd <$> counts

  isScale = (\r (s, _) -> s < scaleBeats r) <$> row <*> counts

  control :: Signal dom Control
  control = register idle (controlOf <$> row <*> beats <*> isScale <*> dataCount)
   where
    controlOf Row{dataBeats} (Just _) False n = Control True (n == 0) (n == dataBeats - 1)
    controlOf _ _ _ _ = idle

  -- Group scales of the current row: 16 sets of 4 per beat.
  scaleCommand = commandOf <$> beats <*> isScale <*> (fst <$> counts)
   where
    commandOf (Just beat) True s = Just (s, beat)
    commandOf _ _ _ = Nothing

  scaleBeat :: Signal dom Beat
  scaleBeat = delay 0 (asyncRam d4 ((\n -> truncateB (n `shiftR` 4) :: Unsigned 2) <$> dataCount) scaleCommand)

  groupScales :: Signal dom (Vec 4 (Unsigned 8))
  groupScales = groupOf <$> scaleBeat <*> delay 0 (truncateB <$> dataCount)
   where
    groupOf beat n = map unpack (elements ((elements beat :: Vec 16 (BitVector 32)) !! (n :: Unsigned 4)))

  beat1 :: Signal dom Beat
  beat1 = delay 0 (fromMaybe 0 <$> beats)

  isWeights = (== Weights) . mode <$> row

  control2 = register idle control

  -- Cycle 2: the beat and the vectors meet. In KeyQuery mode the high halves go to the first two trees and
  -- the low halves to the other two.
  operands :: Signal dom (Vec 128 (Signed 5))
  operands = delay (repeat 0) (arrangement <$> isWeights <*> beat1)
   where
    arrangement True  beat = map (\w -> extend (unpack w :: Signed 4)) (elements beat)
    arrangement False beat =
      let ks = elements beat :: Vec 64 (BitVector 8)
      in map (\k -> extend (unpack (slice d7 d4 k) :: Signed 4)) ks
         ++ map (\k -> unpack (0 ++# slice d3 d0 k)) ks

  scales :: Signal dom (Vec 4 (Unsigned 8))
  scales = delay (repeat 0) (mux isWeights groupScales (pure (16 :> 16 :> 1 :> 1 :> Nil)))

  position vector = (lane control2 operands firstVector scales, lane control2 operands secondVector scales)
   where
    heads = splitAt d64 <$> vector
    firstVector  = delay (repeat 0) (mux isWeights vector ((\(a, _) -> a ++ a) <$> heads))
    secondVector = delay (repeat 0) ((\(_, b) -> b ++ b) <$> heads)

-- | One position with its vector memory and output scaling, for measuring area and speed.
{-# ANN engineTop
  (Synthesize
    { t_name   = "engine"
    , t_inputs =
        [ PortName "clk", PortName "rst", PortName "en"
        , PortName "row", PortName "beat", PortName "vector_write"
        , PortName "mantissa", PortName "shift"
        ]
    , t_output = PortProduct "" [ PortName "projected", PortName "sum_a", PortName "sum_b" ]
    }) #-}
{-# OPAQUE engineTop #-}
engineTop
  :: Clock System
  -> Reset System
  -> Enable System
  -> Signal System Row
  -> Signal System (Maybe Beat)
  -> Signal System (Maybe (Unsigned 6, Vec 128 (Signed 8)))
  -> Signal System (Unsigned 16)
  -> Signal System (Unsigned 6)
  -> (Signal System (Maybe (Signed 32)), Signal System (Maybe (Signed 32)), Signal System (Maybe (Signed 32)))
engineTop = exposeClockResetEnable $ \row beat vectorWrite mantissa amount ->
  let vector = blockRam (replicate d64 (repeat 0)) address (register Nothing vectorWrite)
      (address, outputs) = engine (register (Row Weights 1 16) row) (register Nothing beat) (vector :> Nil)
      (a, b) = head outputs
  in (rescaler a (register 0 mantissa) (register 0 amount), a, b)
