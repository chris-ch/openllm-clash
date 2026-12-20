-- | The shared engine: multiplies rows arriving from DRAM by INT8 vectors held on chip.
--
-- One 512-bit beat per cycle, in one of two modes:
--
-- * 'Weights': a row is 1 or 3 beats of group scales, then 16 or 48 beats of 128 weights.
-- * 'KeyQuery': a K vector is 2 beats of 64 INT8 values, used by two query heads at once.
--
-- Element 0 is in the lowest bits of a beat. The engine consists of @pairs@: each multiplies every beat by two vectors,
-- for two token positions in 'Weights' mode, and for the two query heads of one position in 'KeyQuery' mode.
module OpenLLM.Engine.Engine
  ( Mode(..), Row(..), Beat, engine, engineLatency, engineTop
  ) where

import Clash.Prelude
import Data.Maybe (fromMaybe)
import OpenLLM.Engine.Lane (Control(..), idle, lanePair)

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

-- | Cycles from the last beat of a row until its sums.
engineLatency :: SNat 13
engineLatency = SNat

-- | The two sums of a pair belong to its two vectors, or in 'KeyQuery' mode to the two query heads.
engine
  :: forall pairs dom. HiddenClockResetEnable dom
  => Signal dom Row
  -> Signal dom (Maybe Beat)
  -> Vec pairs (Vec 2 (Signal dom (Vec 128 (Signed 8))))
     -- ^ read data, one cycle after the address. 'KeyQuery' mode uses the first: 64 elements of each query head.
  -> ( Signal dom (Unsigned 6)       -- ^ read address for the vectors
     , Vec pairs (Vec 2 (Signal dom (Maybe (Signed 32)))) )
engine row beats vectors = (dataCount, map pair vectors)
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

  pair vs = lanePair control2 operands (firstVector :> secondVector :> Nil) scales
   where
    query = splitAt d64 <$> head vs
    firstVector  = delay (repeat 0) (mux isWeights (head vs) ((\(a, _) -> a ++ a) <$> query))
    secondVector = delay (repeat 0) (mux isWeights (last vs) ((\(_, b) -> b ++ b) <$> query))

-- | Four positions with their vector memories, for measuring area and speed. All vectors are written one by one.
{-# ANN engineTop
  (Synthesize
    { t_name   = "engine"
    , t_inputs =
        [ PortName "clk", PortName "rst", PortName "en"
        , PortName "row", PortName "beat", PortName "vector_write"
        ]
    , t_output = PortName "sums"
    }) #-}
{-# OPAQUE engineTop #-}
engineTop
  :: Clock System
  -> Reset System
  -> Enable System
  -> Signal System Row
  -> Signal System (Maybe Beat)
  -> Signal System (Maybe (Index 4, Unsigned 6, Vec 128 (Signed 8)))
  -> Signal System (Vec 2 (Vec 2 (Maybe (Signed 32))))
engineTop = exposeClockResetEnable $ \row beat vectorWrite ->
  let memories = unconcat d2 (map memory indicesI)
      memory i = blockRam (replicate d64 (repeat 0)) address (register Nothing (entryOf i <$> vectorWrite))
      entryOf i w = case w of { Just (n, a, v) | n == i -> Just (a, v); _ -> Nothing }
      (address, outputs) = engine (register (Row Weights 1 16) row) (register Nothing beat) memories
  in register (repeat (repeat Nothing)) (bundle (map bundle outputs))
