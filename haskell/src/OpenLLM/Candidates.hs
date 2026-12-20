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
candidates restart new = list
 where
  list = register (repeat Nothing) (nextList <$> restart <*> register Nothing new <*> larger <*> list)
  larger = delay (repeat False) (map . isLarger <$> new <*> list)

  isLarger (Just n) (Just old) = logit n > logit old
  isLarger _ _ = True  -- also when nothing is there yet

  nextList True _ _ _ = repeat Nothing
  nextList _ (Just n) ls l = zipWith4 (nextEntry n) (False +>> ls) ls (Nothing +>> l) l
  nextList _ Nothing _ l = l
  -- Everything after the first smaller one moves down.
  nextEntry n aboveLarger here above old
    | not here    = old
    | aboveLarger = above
    | otherwise   = Just n
