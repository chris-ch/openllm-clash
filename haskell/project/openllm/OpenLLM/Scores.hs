{-# LANGUAGE NoStarIsType #-}
-- | Attention scores for two query heads: scales the sums of the engine, stores them, and turns them into
-- exponentials once the largest one is known (steps 1 to 4 of "Attention" in doc/qwen3-numerics.md).
--
-- A position takes at least two cycles, so one multiplier chain and one exponential unit serve both heads.
module OpenLLM.Scores
  ( Position, QueryScale, KeyScale(..), scores, readLatency
  ) where

import Clash.Prelude
import OpenLLM.Arithmetic (after, roundShift)
import OpenLLM.Exponential (exponential)

type Position = Index 8192

-- | Mantissa and exponent of a query vector.
type QueryScale = (Unsigned 16, Signed 6)

data KeyScale = KeyScale
  { mantissa :: Unsigned 11
  , power    :: Signed 6
  , oldest   :: Bool          -- ^ first position: start a new list of scores
  , newest   :: Bool          -- ^ last position
  } deriving (Generic, NFDataX, Show, Eq)

-- | Cycles from a read request until the exponentials are available.
readLatency :: SNat 20
readLatency = SNat

-- | Positions and read requests may each come every second cycle at most. The query scales must not change
-- from the first position until the list is complete.
scores
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Vec 2 QueryScale)                            -- ^ one for each query head
  -> Signal dom (Maybe (KeyScale, Vec 2 (Signed 32)))         -- ^ one position, with the sums of both heads
  -> Signal dom (Maybe Position)                              -- ^ read request
  -> ( Signal dom Bool                                        -- ^ the list is complete: reading may start
     , Signal dom (Vec 2 (Unsigned 18)) )                     -- ^ U1.17, kept until the next one is due
scores queries input request = (complete, exponentials)
 where
  hold :: NFDataX a => a -> Signal dom a -> Signal dom a
  hold = delay

  -- 1/sqrt(128) = 46341 / 2^19 is included in the mantissa of the query.
  scaled :: Signal dom (Vec 2 (Unsigned 16))
  scaled = sequenceA (map one (sequenceA queries))
   where
    one q = hold 0 (reduce <$> (hold 0 . hold 0) ((\(m, _) -> mul m (46341 :: Unsigned 16)) <$> hold (0, 0) q))
    reduce p = truncateB ((p + 32768) `shiftR` 16 :: Unsigned 32)

  -- One position becomes two cycles: first head 0, then head 1.
  arrives = maybe False (const True) <$> input
  turn0 = after d1 arrives
  turn1 = after d2 arrives
  held = hold (KeyScale 0 0 False False, repeat 0) ((\i old -> maybe old id i) <$> input <*> held)
  key = fst <$> held
  keyNow = mux turn0 key (hold (KeyScale 0 0 False False) keyNow)
  head1 = hold False turn0

  pick :: Bool -> Vec 2 a -> a
  pick one v = if one then v !! (1 :: Index 2) else v !! (0 :: Index 2)

  -- 3 cycles for the product of the scales, 4 for the product with the sum, 3 to round.
  factor :: Signal dom (Unsigned 27)
  factor = hold 0 . hold 0 $ mul <$> hold 0 (pick <$> head1 <*> scaled) <*> hold 0 (mantissa <$> keyNow)

  second = hold 0 ((\(_, v) -> v !! (1 :: Index 2)) <$> held)
  dot = hold 0 . hold 0 . hold 0 $
    (\h (_, v) s -> truncateB (if h then s else v !! (0 :: Index 2))) <$> head1 <*> held <*> second :: Signal dom (Signed 22)

  wide :: Signal dom (Signed 52)
  wide = fmap resize . hold 0 . hold 0 . hold 0 $
    (mul <$> hold 0 dot <*> hold 0 (fromIntegral <$> factor :: Signal dom (Signed 28)) :: Signal dom (Signed 50))

  -- Never negative for normalised queries and keys; clipped to be safe.
  amount :: Signal dom (Unsigned 6)
  amount = foldl (\s _ -> hold 0 s) (shiftOf <$> head1 <*> queries <*> keyNow) (repeat () :: Vec 7 ())
  shiftOf h qs k = fromIntegral (max 0 (19 + extend (snd (pick h qs)) + extend (power k) :: Signed 8))

  score :: Signal dom (Signed 32)
  score = roundShift wide amount

  ready0 = after d10 turn0
  ready1 = after d10 turn1
  flag f = after d10 ((&&) <$> turn1 <*> (f <$> keyNow))
  starts = after d10 ((&&) <$> turn0 <*> (oldest <$> key))

  -- Both scores of a position are stored together.
  score0 = hold 0 (mux ready0 score score0)
  place :: Signal dom Position
  place = register 0 ((\new r p -> if new then 0 else if r then satSucc SatWrap p else p)
                      <$> starts <*> ready1 <*> place)
  write = (\r p a b -> if r then Just (p, (a, b)) else Nothing) <$> ready1 <*> place <*> score0 <*> score
  readPlace = maybe 0 id <$> request

  -- Two banks of 4,096, each as deep as one UltraRAM: deeper memories would become slow chains of block RAM.
  banks :: Vec 2 (Signal dom (Signed 32, Signed 32))
  banks = map bank (False :> True :> Nil)
  bank upper = blockRamU NoClearOnReset (SNat @4096) (const (errorX "score not written")) (within <$> readPlace)
                         ((\w -> case w of { Just (p, v) | isUpper p == upper -> Just (within p, v); _ -> Nothing }) <$> write)
  within p = truncateB (fromIntegral p :: Unsigned 13) :: Unsigned 12
  isUpper p = bitToBool (msb (fromIntegral p :: Unsigned 13))

  best :: (Signal dom (Signed 32), Signal dom (Signed 32))
  best = (largest ready0 starts, largest ready1 (hold False starts))
  largest now new = b
   where b = hold 0 ((\r n s old -> if not r then old else if n then s else max s old) <$> now <*> new <*> score <*> b)

  complete = after d1 (flag newest)

  -- Reading: 3 cycles for the memory, 2 for the distance, 13 for the exponential, 2 to collect both.
  asked = maybe False (const True) <$> request
  read3 = hold (errorX "score not read")
            ((\upper a b -> if upper then b else a) <$> hold False (hold False (isUpper <$> readPlace))
             <*> hold (errorX "score not read") (banks !! (0 :: Index 2)) <*> hold (errorX "score not read") (banks !! (1 :: Index 2)))
  turnB = after d4 asked
  distance :: Signal dom (Unsigned 20)
  distance = hold 0 (clip <$> hold 0 (far <$> turnB <*> bundle best <*> read3 <*> hold 0 (snd <$> read3)))
  far h (top0, top1) (a, _) b = (if h then sub top1 b else sub top0 a) :: Signed 33
  clip d = if d >= 1048576 then maxBound else truncateB (bitCoerce d :: Unsigned 33)

  e = exponential distance
  first = hold 0 e
  exponentials = hold (repeat 0) ((\now a b old -> if now then a :> b :> Nil else old)
                                  <$> after d15 turnB <*> first <*> e <*> exponentials)
