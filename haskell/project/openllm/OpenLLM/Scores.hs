-- | Attention scores for two query heads: scales the sums of the engine, stores them, and turns them into
-- exponentials once the largest one is known (steps 1 to 4 of "Attention" in doc/qwen3-numerics.md).
--
-- A position takes at least two cycles, so one multiplier chain and one exponential unit serve both heads.
module OpenLLM.Scores
  ( Position, QueryScale, KeyScale(..), scores, readLatency
  ) where

import Clash.Prelude
import OpenLLM.Arithmetic (flagDelay, roundingShifter)
import OpenLLM.Exponential (exponential)
import Data.Maybe (isJust, fromMaybe)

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
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  -- 1/sqrt(128) = 46341 / 2^19 is included in the mantissa of the query.
  scaled :: Signal dom (Vec 2 (Unsigned 16))
  scaled = traverse one (sequenceA queries)
   where
    one q = pipe 0 (reduction <$> (pipe 0 . pipe 0) ((\(m, _) -> mul m (46341 :: Unsigned 16)) <$> pipe (0, 0) q))
    reduction p = truncateB ((p + 32768) `shiftR` 16 :: Unsigned 32)

  -- One position becomes two cycles: first head 0, then head 1.
  arrival = isJust <$> input
  turn0 = flagDelay d1 arrival
  turn1 = flagDelay d2 arrival
  held = pipe (KeyScale { mantissa = 0, power = 0, oldest = False, newest = False }, repeat 0) (flip fromMaybe <$> input <*> held)
  key = fst <$> held
  keyNow = mux turn0 key (pipe (KeyScale { mantissa = 0, power = 0, oldest = False, newest = False }) keyNow)
  head1 = pipe False turn0

  headSelector :: Bool -> Vec 2 a -> a
  headSelector one v = if one then v !! (1 :: Index 2) else v !! (0 :: Index 2)

  -- 3 cycles for the product of the scales, 4 for the product with the sum, 3 to round.
  factor :: Signal dom (Unsigned 27)
  factor = pipe 0 . pipe 0 $ mul <$> pipe 0 (headSelector <$> head1 <*> scaled) <*> pipe 0 (mantissa <$> keyNow)

  second = pipe 0 ((\(_, v) -> v !! (1 :: Index 2)) <$> held)
  dot = pipe 0 . pipe 0 . pipe 0 $
    (\h (_, v) s -> truncateB (if h then s else v !! (0 :: Index 2))) <$> head1 <*> held <*> second :: Signal dom (Signed 22)

  wide :: Signal dom (Signed 52)
  wide = fmap resize . pipe 0 . pipe 0 . pipe 0 $
    (mul <$> pipe 0 dot <*> pipe 0 (fromIntegral <$> factor :: Signal dom (Signed 28)) :: Signal dom (Signed 50))

  -- Never negative for normalised queries and keys; clipped to be safe.
  amount :: Signal dom (Unsigned 6)
  amount = foldl (\s _ -> pipe 0 s) (shiftOf <$> head1 <*> queries <*> keyNow) (repeat () :: Vec 7 ())
  shiftOf h qs k = fromIntegral (max 0 (19 + extend (snd (headSelector h qs)) + extend (power k) :: Signed 8))

  score :: Signal dom (Signed 32)
  score = roundingShifter wide amount

  ready0 = flagDelay d10 turn0
  ready1 = flagDelay d10 turn1
  flag f = flagDelay d10 ((&&) <$> turn1 <*> (f <$> keyNow))
  listStart = flagDelay d10 ((&&) <$> turn0 <*> (oldest <$> key))

  -- Both scores of a position are stored together.
  score0 = pipe 0 (mux ready0 score score0)
  place :: Signal dom Position
  place = register 0 ((\new r p -> if new then 0 else if r then satSucc SatWrap p else p)
                      <$> listStart <*> ready1 <*> place)
  scoreWrite = (\r p a b -> if r then Just (p, (a, b)) else Nothing) <$> ready1 <*> place <*> score0 <*> score
  readPlace = fromMaybe 0 <$> request

  -- Two banks of 4,096, each as deep as one UltraRAM: deeper memories would become slow chains of block RAM.
  banks :: Vec 2 (Signal dom (Signed 32, Signed 32))
  banks = map bank (False :> True :> Nil)
  bank upper = blockRamU NoClearOnReset (SNat @4096) (const (errorX "score not written")) (within <$> readPlace)
                         ((\case
    Just (p, v) | isUpper p == upper -> Just (within p, v)
    _ -> Nothing) <$> scoreWrite)
  within p = truncateB (fromIntegral p :: Unsigned 13) :: Unsigned 12
  isUpper p = bitToBool (msb (fromIntegral p :: Unsigned 13))

  best :: (Signal dom (Signed 32), Signal dom (Signed 32))
  best = (largest ready0 listStart, largest ready1 (pipe False listStart))
  largest now new = b
   where b = pipe 0 ((\r n s old -> if not r then old else if n then s else max s old) <$> now <*> new <*> score <*> b)

  complete = flagDelay d1 (flag newest)

  -- Reading: 3 cycles for the memory, 2 for the distance, 13 for the exponential, 2 to collect both.
  requested = isJust <$> request
  scores3 = pipe (errorX "score not read")
            ((\upper a b -> if upper then b else a) <$> pipe False (pipe False (isUpper <$> readPlace))
             <*> pipe (errorX "score not read") (banks !! (0 :: Index 2)) <*> pipe (errorX "score not read") (banks !! (1 :: Index 2)))
  turnB = flagDelay d4 requested
  distance :: Signal dom (Unsigned 20)
  distance = pipe 0 (clippedDistance <$> pipe 0 (distanceBelow <$> turnB <*> bundle best <*> scores3 <*> pipe 0 (snd <$> scores3)))
  distanceBelow h (top0, top1) (a, _) b = (if h then sub top1 b else sub top0 a) :: Signed 33
  clippedDistance d = if d >= 1048576 then maxBound else truncateB (bitCoerce d :: Unsigned 33)

  e = exponential distance
  first = pipe 0 e
  exponentials = pipe (repeat 0) ((\now a b old -> if now then a :> b :> Nil else old)
                                  <$> flagDelay d15 turnB <*> first <*> e <*> exponentials)
