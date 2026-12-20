-- | Multiplies one set of 128 operands by two vectors at once: 128 multipliers, four adder trees and two accumulators.
--
-- Each tree of 32 products is multiplied by its own scale. With weights, the scales are the group scales.
-- With 8-bit operands split into a high and a low half, they are 16 and 1, which puts the halves together.
--
-- Both vectors go through the same multipliers and trees, packed into one number: second * 2^18 + first. A sum of 32
-- products of the first vector fits in 17 bits, so it never reaches the second one, apart from a borrow when it is
-- negative.
module OpenLLM.Engine.Lane
  ( Control(..), idle, lanePair
  ) where

import Clash.Annotations.SynthesisAttributes (Attr(StringAttr), annotate)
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

-- | The results appear 11 cycles after the last beat of a sum. A beat can enter every cycle.
lanePair
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom Control
  -> Signal dom (Vec 128 (Signed 5))
  -> Vec 2 (Signal dom (Vec 128 (Signed 8)))
  -> Signal dom (Vec 4 (Unsigned 8))
  -> Vec 2 (Signal dom (Maybe (Signed 32)))
lanePair control as vectors scales = map result groupSums
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  products :: Signal dom (Vec 4 (Vec 32 (Signed 31)))
  products = unconcat d32 <$> bundle (zipWith3 product2 (unbundle as) (unbundle (head vectors)) (unbundle (last vectors)))

  -- Sits with all its registers in one DSP slice. Without the attribute, Vivado builds it from LUTs.
  product2 :: Signal dom (Signed 5) -> Signal dom (Signed 8) -> Signal dom (Signed 8) -> Signal dom (Signed 31)
  product2 w a b = pipe 0 (pipe 0 (truncateB <$> product'))
   where
    packed = pipe 0 ((\x y -> (resize y `shiftL` 18) + resize x) <$> a <*> b) :: Signal dom (Signed 27)
    product' = annotate (StringAttr "use_dsp" "yes" :> Nil) (mul <$> packed <*> pipe 0 w) :: Signal dom (Signed 32)

  eighths :: Signal dom (Vec 4 (Vec 8 (Signed 33)))
  eighths = pipe (repeat (repeat 0)) (map (pairSums . pairSums) <$> products)

  halves :: Signal dom (Vec 4 (Vec 2 (Signed 35)))
  halves = pipe (repeat (repeat 0)) (map (pairSums . pairSums) <$> eighths)

  -- 32 products of at most 15 x 127 need 17 bits, not 18.
  totals :: Signal dom (Vec 4 (Signed 35))
  totals = pipe (repeat 0) (map (truncateB . head . pairSums) <$> halves)

  groupSums :: Vec 2 (Signal dom (Vec 4 (Signed 17)))
  groupSums = map (pipe (repeat 0)) ((map truncateB <$> totals) :> (map upper <$> totals) :> Nil)
  upper t = unpack (slice d34 d18 t) + (if testBit t 17 then 1 else 0)

  groupScales :: Signal dom (Vec 4 (Signed 9))
  groupScales = foldl (\s _ -> pipe (repeat 0) s) (map (\s -> bitCoerce (0 :: Bit, s)) <$> scales) (replicate d7 ())

  control10 :: Signal dom Control
  control10 = last (iterate d11 (register idle) control)

  done :: Signal dom Bool
  done = register False ((\c -> valid c && final c) <$> control10)

  result sums = (\ok x -> if ok then Just x else Nothing) <$> done <*> accumulator
   where
    -- The registers around this product are absorbed by the DSP slices. At most 32,512 x 255.
    scaled :: Signal dom (Vec 4 (Signed 24))
    scaled = pipe (repeat 0) . pipe (repeat 0) $ map truncateB <$> (zipWith mul <$> sums <*> groupScales)

    beatSum :: Signal dom (Signed 26)
    beatSum = pipe 0 (head . pairSums . pairSums <$> scaled)

    accumulator :: Signal dom (Signed 32)
    accumulator = pipe 0 (nextTotal <$> control10 <*> beatSum <*> accumulator)

  nextTotal Control{valid, first} x total
    | not valid = total
    | first     = resize x
    | otherwise = total + resize x
