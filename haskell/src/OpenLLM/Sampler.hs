-- | The random choice of the next token among the candidates, as in "Random choice" in doc/qwen3-numerics.md. The
-- software in host/sampler.py makes the same choices.
module OpenLLM.Sampler
  ( Settings(..), Request(..), sampler, nextRandom, largestDistance
  ) where

import Clash.Prelude
import OpenLLM.Arithmetic (delayLine)
import Data.Maybe (fromMaybe, isJust)
import OpenLLM.Candidates (Candidate(..), Token)
import OpenLLM.Exponential (exponential)

data Settings = Settings
  { scale :: Unsigned 16  -- ^ 1 / temperature, U8.8; 0 always takes the best candidate
  , share :: Unsigned 16  -- ^ top p, in 65,535ths; 0 always takes the best candidate
  } deriving (Generic, NFDataX, Show, Eq)

data Request = Request
  { offered  :: Vec 20 (Maybe Candidate)  -- ^ best first; the first one is there
  , settings :: Settings
  , random   :: Unsigned 16
  } deriving (Generic, NFDataX, Show, Eq)

-- | xorshift32. The state must not be 0.
nextRandom :: BitVector 32 -> BitVector 32
nextRandom x0 = x3
 where
  x1 = x0 `xor` (x0 `shiftL` 13)
  x2 = x1 `xor` (x1 `shiftR` 17)
  x3 = x2 `xor` (x2 `shiftL` 5)

-- | Larger distances give the weight 0, like this one.
largestDistance :: Unsigned 20
largestDistance = maxBound

data Phase
  = Resting
  | Weighing  -- ^ exp(-distance) of each candidate
  | Sharing   -- ^ waits for top p times the total
  | Keeping   -- ^ the best candidates that together reach top p
  | Aiming    -- ^ waits for the random point among those kept
  | Picking   -- ^ the candidate at that point
  deriving (Generic, NFDataX, Show, Eq)

data Work = Work
  { phase   :: Phase
  , step    :: Unsigned 5
  , arrived :: Unsigned 5
  , list    :: Vec 20 (Maybe Candidate)  -- ^ turned by one place in each step of weighing and picking
  , first   :: Candidate
  , rule    :: Settings
  , point   :: Unsigned 16
  , weights :: Vec 20 (Unsigned 18)      -- ^ U1.17, turned by one place in each step of keeping and picking
  , total   :: Unsigned 23
  , before  :: Unsigned 23               -- ^ sum of the weights before the current one
  , kept    :: Unsigned 23
  , limit   :: Unsigned 39
  , target  :: Unsigned 23
  , chosen  :: Maybe Token
  } deriving (Generic, NFDataX, Show, Eq)

resting :: Work
resting = Work Resting 0 0 (repeat Nothing) (Candidate 0 0) (Settings 0 0) 0 (repeat 0) 0 0 0 0 0 Nothing

-- | A request is taken only while resting. The choice comes about 80 cycles later, for one cycle.
sampler
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Maybe Request)
  -> Signal dom (Maybe Token)
sampler request = chosen <$> work
 where
  work = register resting (next <$> request <*> arrival <*> limitNow <*> targetNow <*> work)

  -- The distances to the best candidate, scaled by 1 / temperature, go through the exponential one per cycle.
  offer = (\w -> if phase w == Weighing && step w < 20 then Just (head (list w)) else Nothing) <$> work
  difference = register Nothing ((\o w -> fmap (fmap (\c -> resize (logit (first w)) - resize (logit c) :: Signed 25)) o) <$> offer <*> work)
  product' = register Nothing ((\d w -> fmap (fmap (\x -> (bitCoerce x :: Unsigned 25) `mul` scale (rule w))) d) <$> difference <*> work)
  distance = register Nothing (fmap (fmap (\p -> if p > resize largestDistance then largestDistance else truncateB (p :: Unsigned 41))) <$> product')
  weight = exponential (maybe 0 (fromMaybe largestDistance) <$> distance)  -- a missing candidate weighs 0
  arrival = (\a x -> if a then Just x else Nothing) <$> delayLine d13 False (isJust <$> distance) <*> weight

  -- Products from the registers of the work, ready 2 cycles later.
  limitNow = register 0 (register 0 ((\w -> share (rule w) `mul` total w) <$> work))
  targetNow = register 0 ((\p -> truncateB (p `shiftR` 16)) <$> register 0 ((\w -> point w `mul` kept w) <$> work))

next :: Maybe Request -> Maybe (Unsigned 18) -> Unsigned 39 -> Unsigned 23 -> Work -> Work
next request arrival limitNow targetNow w = case phase w of
  Resting -> case request of
    Just (Request l s r) -> case l of
      Just best :> Just _ :> _ | scale s /= 0 && share s /= 0 ->
        w' { phase = Weighing, step = 0, arrived = 0, list = l, first = best, rule = s, point = r, total = 0 }
      Just best :> _ -> w' { chosen = Just (token best) }
      _ -> w' { chosen = Just 0 }  -- not used: there is always a best candidate
    Nothing -> w'
  Weighing ->
    let w'' = if step w < 20 then w' { step = step w + 1, list = rotateLeftS (list w) d1 } else w'
    in case arrival of
      Just x | arrived w == 19 -> w'' { weights = weights w <<+ x, total = total w + resize x, phase = Sharing, step = 0 }
             | otherwise       -> w'' { weights = weights w <<+ x, total = total w + resize x, arrived = arrived w + 1 }
      Nothing -> w''
  Sharing
    | step w == 3 -> w' { phase = Keeping, step = 0, limit = limitNow, before = 0, kept = 0 }
    | otherwise   -> w' { step = step w + 1 }
  Keeping ->
    let x = resize (head (weights w))
        keeping = (resize (before w) `shiftL` 16) - resize (before w) < limit w  -- before * 65,535 < top p * total
        w'' = w' { before = before w + x, kept = if keeping then kept w + x else kept w, weights = rotateLeftS (weights w) d1 }
    in if step w == 19 then w'' { phase = Aiming, step = 0 } else w'' { step = step w + 1 }
  Aiming
    | step w == 3 -> w' { phase = Picking, step = 0, target = targetNow, before = 0 }
    | otherwise   -> w' { step = step w + 1 }
  Picking ->
    let x = resize (head (weights w))
    in if before w + x > target w
         then w' { phase = Resting, chosen = Just (maybe (token (first w)) token (head (list w))) }
       else if step w == 19
         then w' { phase = Resting, chosen = Just (token (first w)) }  -- not used: the kept weights reach beyond the target
       else w' { step = step w + 1, before = before w + x, weights = rotateLeftS (weights w) d1, list = rotateLeftS (list w) d1 }
 where
  w' = w { chosen = Nothing }
