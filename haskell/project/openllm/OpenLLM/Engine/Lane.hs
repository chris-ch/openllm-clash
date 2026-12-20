{-# LANGUAGE NoStarIsType #-}
-- | 128 multipliers, four adder trees and one accumulator.
--
-- Each tree of 32 products is multiplied by its own scale. With weights, the scales are the group scales.
-- With 8-bit operands split into a high and a low half, they are 16 and 1, which puts the halves together.
module OpenLLM.Engine.Lane
  ( Control(..), idle, lane
  ) where

import Clash.Prelude

-- | Travels with the operands of one beat.
data Control = Control
  { valid :: Bool
  , first :: Bool  -- ^ start a new sum
  , final :: Bool  -- ^ the sum is complete after this beat
  } deriving (Generic, NFDataX, Show, Eq)

idle :: Control
idle = Control False False False

-- | Add neighbours, one bit wider so that nothing overflows.
addPairs :: (KnownNat n, KnownNat b) => Vec (n * 2) (Signed b) -> Vec n (Signed (b + 1))
addPairs = map (\pair -> add (pair !! (0 :: Index 2)) (pair !! (1 :: Index 2))) . unconcat d2

-- | The result appears 9 cycles after the last beat of a sum. A beat can enter every cycle.
lane
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom Control
  -> Signal dom (Vec 128 (Signed 5))
  -> Signal dom (Vec 128 (Signed 8))
  -> Signal dom (Vec 4 (Unsigned 8))
  -> Signal dom (Maybe (Signed 32))
lane control as bs scales = result
 where
  hold :: NFDataX a => a -> Signal dom a -> Signal dom a
  hold = delay

  products :: Signal dom (Vec 4 (Vec 32 (Signed 13)))
  products = hold (repeat (repeat 0)) (unconcat d32 <$> (zipWith mul <$> as <*> bs))

  eighths :: Signal dom (Vec 4 (Vec 8 (Signed 15)))
  eighths = hold (repeat (repeat 0)) (map (addPairs . addPairs) <$> products)

  halves :: Signal dom (Vec 4 (Vec 2 (Signed 17)))
  halves = hold (repeat (repeat 0)) (map (addPairs . addPairs) <$> eighths)

  -- 32 products of at most 15 x 127 need 17 bits, not 18.
  groupSums :: Signal dom (Vec 4 (Signed 17))
  groupSums = hold (repeat 0) (map (truncateB . head . addPairs) <$> halves)

  groupScales :: Signal dom (Vec 4 (Signed 9))
  groupScales = hold3 (map (\s -> bitCoerce (0 :: Bit, s)) <$> scales)
   where hold3 = hold (repeat 0) . hold (repeat 0) . hold (repeat 0) . hold (repeat 0)

  -- The registers around this product are absorbed by the DSP slices. At most 32,512 x 255.
  scaled :: Signal dom (Vec 4 (Signed 24))
  scaled = hold (repeat 0) . hold (repeat 0) $
    map truncateB <$> (zipWith mul <$> hold (repeat 0) groupSums <*> hold (repeat 0) groupScales)

  beatSum :: Signal dom (Signed 26)
  beatSum = hold 0 (head . addPairs . addPairs <$> scaled)

  control8 :: Signal dom Control
  control8 = last (iterate d9 (register idle) control)

  accumulator :: Signal dom (Signed 32)
  accumulator = hold 0 (accumulate <$> control8 <*> beatSum <*> accumulator)

  accumulate Control{valid, first} x total
    | not valid = total
    | first     = resize x
    | otherwise = total + resize x

  done :: Signal dom Bool
  done = register False ((\c -> valid c && final c) <$> control8)

  result = (\ok x -> if ok then Just x else Nothing) <$> done <*> accumulator
