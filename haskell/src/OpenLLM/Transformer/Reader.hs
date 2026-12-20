-- | Turns a read job into bursts of at most 64 beats that stay within 4 KiB.
module OpenLLM.Transformer.Reader
  ( ReadJob(..), Burst(..), reader
  ) where

import Clash.Prelude
import Data.Maybe (isNothing)
import OpenLLM.Transformer.Layout

data ReadJob
  = Range Address (Unsigned 22)
    -- ^ first beat, number of beats (at least 1)
  | Cache (Unsigned 8) (Unsigned 13)
    -- ^ One KV head, counted over all layers, up to the given position: all of K, then all of V. Each 32 positions
    -- are one beat of scales, then up to 64 beats of vectors.
  deriving (Generic, NFDataX, Show, Eq)

data Burst = Burst
  { address :: Address
  , beats   :: Unsigned 7  -- ^ 1 to 64
  } deriving (Generic, NFDataX, Show, Eq)

data State
  = Resting
  | Reading Address (Unsigned 22)
  | Caching Bool Bool (Unsigned 8) (Unsigned 8) (Unsigned 13)
    -- ^ V instead of K, vectors instead of scales, KV head, which 32 positions, newest position
  deriving (Generic, NFDataX, Show, Eq)

-- | Takes a job when all bursts of the previous one are requested. A burst stays until it is accepted.
reader
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Maybe ReadJob)
  -> Signal dom Bool                 -- ^ the memory accepts the burst
  -> Signal dom (Maybe Burst)
reader job accepted = request
 where
  request = register Nothing ((\free s old -> if free then burst s else old) <$> free' <*> state <*> request)
  free' = (\a r -> a || isNothing r) <$> accepted <*> request

  state = register Resting (step <$> job <*> free' <*> state)
  step (Just j) _ Resting = case j of
    Range a n -> Reading a n
    Cache b p -> Caching False False b 0 p
  step _ True s = nextState s
  step _ _ s = s

  size a n = if n < room then truncateB n else truncateB room :: Unsigned 7
   where room = 64 - zeroExtend (truncateB a :: Unsigned 6) :: Unsigned 22

  nextState s = case s of
    Reading a n
      | zeroExtend (size a n) == n -> Resting
      | otherwise -> Reading (a + resize (size a n)) (n - resize (size a n))
    Caching values False b i p -> Caching values True b i p
    Caching values True b i p
      | i /= truncateB (p `shiftR` 5) -> Caching values False b (i + 1) p
      | values    -> Resting
      | otherwise -> Caching True False b 0 p
    Resting -> Resting

  burst s = case s of
    Resting -> Nothing
    Reading a n -> Just (Burst a (size a n))
    Caching values False b i _ -> Just (Burst (fromIntegral (if values then valueScalesAt else keyScalesAt) + unpack (0 ++# pack b ++# pack i)) 1)
    Caching values True b i p ->
      Just (Burst (fromIntegral (if values then valuesAt else keysAt) + unpack (0 ++# pack b ++# pack i ++# (0 :: BitVector 6)))
                  (if i == truncateB (p `shiftR` 5) then (zeroExtend (truncateB p :: Unsigned 5) + 1) * 2 else 64))
