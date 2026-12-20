-- | Keeps the 20 largest logits in order, so that no buffer for the whole vocabulary is needed.
module OpenLLM.Candidates
  ( Token, Logit, Candidate(..), candidates
  ) where

import Clash.Prelude

type Token = Unsigned 18

-- | S16.8
type Logit = Signed 24

data Candidate = Candidate
  { token :: Token
  , logit :: Logit
  } deriving (Generic, NFDataX, Show, Eq)

-- | The best one first; of equal logits, the one that came first. Takes a candidate every second cycle at most,
-- and needs 2 cycles to put it in its place.
candidates
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom Bool                -- ^ empty the list
  -> Signal dom (Maybe Candidate)
  -> Signal dom (Vec 20 (Maybe Candidate))
candidates clear new = list
 where
  list = register (repeat Nothing) (update <$> clear <*> register Nothing new <*> larger <*> list)
  larger = delay (repeat False) ((\n l -> map (beats n) l) <$> new <*> list)

  beats (Just n) (Just old) = logit n > logit old
  beats _ _ = True  -- also when nothing is there yet

  update True _ _ _ = repeat Nothing
  update _ (Just n) ls l = zipWith4 (place n) (False +>> ls) ls (Nothing +>> l) l
  update _ Nothing _ l = l
  -- Everything after the first smaller one moves down.
  place n aboveLarger here above old
    | not here    = old
    | aboveLarger = above
    | otherwise   = Just n
