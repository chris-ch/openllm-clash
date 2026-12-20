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
pairSums :: KnownNat n => Vec (n * 2) (Signed b) -> Vec n (Signed (b + 1))
pairSums = map (\pair -> add (pair !! (0 :: Index 2)) (pair !! (1 :: Index 2))) . unconcat d2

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
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  products :: Signal dom (Vec 4 (Vec 32 (Signed 13)))
  products = pipe (repeat (repeat 0)) (unconcat d32 <$> (zipWith mul <$> as <*> bs))

  eighths :: Signal dom (Vec 4 (Vec 8 (Signed 15)))
  eighths = pipe (repeat (repeat 0)) (map (pairSums . pairSums) <$> products)

  halves :: Signal dom (Vec 4 (Vec 2 (Signed 17)))
  halves = pipe (repeat (repeat 0)) (map (pairSums . pairSums) <$> eighths)

  -- 32 products of at most 15 x 127 need 17 bits, not 18.
  groupSums :: Signal dom (Vec 4 (Signed 17))
  groupSums = pipe (repeat 0) (map (truncateB . head . pairSums) <$> halves)

  groupScales :: Signal dom (Vec 4 (Signed 9))
  groupScales = pipe3 (map (\s -> bitCoerce (0 :: Bit, s)) <$> scales)
   where pipe3 = pipe (repeat 0) . pipe (repeat 0) . pipe (repeat 0) . pipe (repeat 0)

  -- The registers around this product are absorbed by the DSP slices. At most 32,512 x 255.
  scaled :: Signal dom (Vec 4 (Signed 24))
  scaled = pipe (repeat 0) . pipe (repeat 0) $
    map truncateB <$> (zipWith mul <$> pipe (repeat 0) groupSums <*> pipe (repeat 0) groupScales)

  beatSum :: Signal dom (Signed 26)
  beatSum = pipe 0 (head . pairSums . pairSums <$> scaled)

  control8 :: Signal dom Control
  control8 = last (iterate d9 (register idle) control)

  accumulator :: Signal dom (Signed 32)
  accumulator = pipe 0 (nextTotal <$> control8 <*> beatSum <*> accumulator)

  nextTotal Control{valid, first} x total
    | not valid = total
    | first     = resize x
    | otherwise = total + resize x

  done :: Signal dom Bool
  done = register False ((\c -> valid c && final c) <$> control8)

  result = (\ok x -> if ok then Just x else Nothing) <$> done <*> accumulator
