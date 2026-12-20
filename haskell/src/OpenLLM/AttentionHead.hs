-- | Attention for one K and V head and the two query heads that use it ("Attention" in doc/qwen3-numerics.md).
--
-- All K vectors come first, then all V vectors, two beats each. The engine is outside, because it also
-- multiplies weights.
module OpenLLM.AttentionHead
  ( HeadBeat(..), attentionHead, attentionWithEngine, attentionHeadTop
  ) where

import Clash.Prelude
import OpenLLM.Arithmetic (flagDelay)
import OpenLLM.Engine.Engine (Beat, Mode(..), Row(..), engine, engineLatency)
import OpenLLM.Scores (KeyScale(..), Position, QueryScale, readLatency, scores)
import qualified OpenLLM.ValueSum as V
import Data.Maybe (isJust, fromMaybe)

-- | Half a K or V vector. Both halves carry the same scale.
data HeadBeat = HeadBeat
  { scale    :: KeyScale
  , elements :: Beat       -- ^ 64 INT8 values, element 0 in the lowest bits
  } deriving (Generic, NFDataX, Show, Eq)

data Phase = Keys | Scoring | Values
  deriving (Generic, NFDataX, Show, Eq)

-- | The query scales, and the query vectors in the engine, must stay the same from the first K beat until the
-- unit is ready for V.
attentionHead
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Vec 2 QueryScale)
  -> Signal dom (Maybe HeadBeat)
  -> Vec 2 (Signal dom (Maybe (Signed 32)))                  -- ^ sums from the engine, 'engineLatency' cycles after a K vector
  -> ( Signal dom Bool                                       -- ^ ready: input is ignored otherwise
     , Signal dom (Maybe Beat)                               -- ^ K beats for the engine
     , Signal dom (Maybe (Index 128, Vec 2 (Signed 32))) )   -- ^ results of both heads, in S16.16
attentionHead queries input sums = (ready, keys, output)
 where
  ready = (\p v -> p == Keys || (p == Values && v)) <$> phase <*> summing
  beat = mux ready input (pure Nothing)
  valid = isJust <$> beat

  nothing = HeadBeat (KeyScale 0 0 False False) 0
  now = fromMaybe nothing <$> beat

  -- The first half of a vector has number 0.
  second = register False (xor <$> second <*> valid)
  vectorEnd = (&&) <$> valid <*> second
  final = (&&) <$> vectorEnd <*> (newest . scale <$> now)

  phase :: Signal dom Phase
  phase = register Keys (next <$> phase <*> final <*> complete)
  next Keys    True _    = Scoring
  next Scoring _    True = Values
  next Values  True _    = Keys
  next p       _    _    = p

  keys = (\p b -> if p == Keys then elements <$> b else Nothing) <$> phase <*> beat

  -- The scale of a K vector waits for its sums.
  scored = flagDelay engineLatency ((\p e -> p == Keys && e) <$> phase <*> vectorEnd)
  delayedScale = foldl (\s _ -> delay (scale nothing) s) (scale <$> now) (replicate engineLatency ())
  position = (\enable s v -> if enable then Just (s, fromMaybe 0 <$> v) else Nothing) <$> scored <*> delayedScale <*> bundle sums

  place :: Signal dom Position
  place = register 0 ((\p e old -> if p /= Values then 0 else if e then satSucc SatWrap old else old)
                      <$> phase <*> vectorEnd <*> place)
  request = (\p v half i -> if p == Values && v && not half then Just i else Nothing)
            <$> phase <*> valid <*> second <*> place

  (complete, exponentials) = scores queries position request

  -- V waits for its exponentials. The sum of the previous list, which may still be read out, has always
  -- received its last beat before this unit is ready for V again.
  arrival = flagDelay readLatency ((\p v -> p == Values && v) <$> phase <*> valid)
  delayedBeat = foldl (\s _ -> delay nothing s) now (replicate readLatency ())
  (summing, output) = V.valueSum (weightedBeat <$> arrival <*> exponentials <*> delayedBeat)
  weightedBeat False _ _ = Nothing
  weightedBeat True e (HeadBeat KeyScale{mantissa = m, power = n, oldest = o, newest = l} v) = Just (V.ValueBeat e m n o l v)

-- | With an engine and a query memory of its own, for tests.
attentionWithEngine
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Vec 2 QueryScale)
  -> Signal dom (Maybe (Index 2, Vec 128 (Signed 8)))
     -- ^ elements 0 to 63 or 64 to 127 of the query: first those of head 0, then those of head 1
  -> Signal dom (Maybe HeadBeat)
  -> (Signal dom Bool, Signal dom (Maybe (Index 128, Vec 2 (Signed 32))))
attentionWithEngine scales queryWrite input = (ready, output)
 where
  (ready, keys, output) = attentionHead scales input (head results)
  (address, results) = engine (pure (Row KeyQuery 0 2)) keys ((query :> query :> Nil) :> Nil)
  query = delay (repeat 0) (asyncRam d2 ((\n -> if n == 0 then 0 else 1 :: Index 2) <$> address) queryWrite)

-- | For measuring area and speed.
{-# ANN attentionHeadTop
  (Synthesize
    { t_name   = "attention_head"
    , t_inputs =
        [ PortName "clk", PortName "rst", PortName "en"
        , PortName "query_scales", PortName "query_write", PortName "beat"
        ]
    , t_output = PortProduct "" [ PortName "ready", PortName "sums" ]
    }) #-}
{-# OPAQUE attentionHeadTop #-}
attentionHeadTop
  :: Clock System -> Reset System -> Enable System
  -> Signal System (Vec 2 QueryScale)
  -> Signal System (Maybe (Index 2, Vec 128 (Signed 8)))
  -> Signal System (Maybe HeadBeat)
  -> (Signal System Bool, Signal System (Maybe (Index 128, Vec 2 (Signed 32))))
attentionHeadTop = exposeClockResetEnable $ \scales queryWrite input ->
  attentionWithEngine (register (repeat (0, 0)) scales) (register Nothing queryWrite) (register Nothing input)
