-- | A design of its own that measures and checks the memory. It reads in the same way as the model, through the same
-- four ports, and has the same connections to the outside as "OpenLLM.Board.Accelerator".
module OpenLLM.Board.MemoryTest
  ( memoryTest, memoryTestTop, patternAt
  ) where

import Clash.Prelude
import Data.Maybe (fromMaybe, isJust)
import OpenLLM.Arithmetic (flagDelay)
import OpenLLM.Board.Axi
import OpenLLM.Board.MemoryPorts
import OpenLLM.Board.RegisterBus (registerBus)
import OpenLLM.Board.RegisterMap
import OpenLLM.Engine.Engine (Beat)
import OpenLLM.Transformer.Layout (Address)
import OpenLLM.Transformer.Reader (ReadJob(..), reader)
import OpenLLM.Transformer.Transformer (Memory(..), Requests(..), Write(..))

-- | What a beat contains after a fill: 16 words that all depend on the address and on the seed.
patternAt :: BitVector 32 -> Address -> Beat
patternAt seed a = pack (reverse (map word indicesI))
 where
  word :: Index 16 -> BitVector 32
  word i = rotateL seed (fromIntegral i) `xor` (pack a ++# (0 :: BitVector 2) ++# truncateB (pack (fromIntegral i :: Unsigned 4)))

memoryTest
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom LiteIn
  -> Vec 4 (Signal dom MasterIn)
  -> (Signal dom LiteOut, Vec 4 (Signal dom MasterOut), Signal dom Bool)
memoryTest bus ports = (answer, masters, finished)
 where
  -- ---------------------------------------------------------------------------------------------------------
  -- Registers

  (answer, written', readAt) = registerBus bus content
  field :: NFDataX a => TestRegister -> a -> (BitVector 32 -> a) -> Signal dom a
  field name initial from = r
   where r = register initial ((\w old -> case w of { Just (a, v) | a == testAddress name -> from v; _ -> old }) <$> written' <*> r)
  operation = field TestOperation 0 truncateB :: Signal dom (BitVector 2)
  image = field TestImage 0 (unpack . truncateB) :: Signal dom Page
  first = field TestFirst 0 (unpack . truncateB) :: Signal dom Address
  count = field TestCount 1 (unpack . truncateB) :: Signal dom (Unsigned 22)
  seed = field TestSeed 0 id
  is o = (== fromIntegral (fromEnum o)) <$> operation

  command name b = (\case { Just (a, v) -> a == testAddress name && testBit v b; _ -> False }) <$> written'
  start = register False ((&&) <$> command TestControl startBit <*> (not <$> active))
  active = register False ((\c e a -> if a then not e else c) <$> command TestControl startBit <*> ended <*> active)
  finished = register False ((\c e s old -> e || (old && not c && not s)) <$> command TestStatus finishedBit <*> ended <*> start <*> finished)

  counter :: Signal dom Bool -> Signal dom (Unsigned 32)
  counter event = n where n = register 0 ((\s e v -> if s then 0 else if e then v + 1 else v) <$> start <*> event <*> n)
  cycles = counter underway
  delay' = counter ((&&) <$> underway <*> ((== 0) <$> beats))
  beats = counter arrived
  wrong = counter (register False (or <$> differences))

  content = register 0 (fold (.|.) <$> bundle (map look registers))
  look (a, v) = (\at' v' -> if at' == a then v' else 0) <$> readAt <*> v
  registers =
       (testAddress TestIdentification, pure testIdentification)
    :> (testAddress TestVersion, pure testVersion)
    :> (testAddress TestStatus, (\(PortErrors r w) f a -> 0 ++# pack w ++# pack r ++# pack f ++# pack a) <$> errors <*> finished <*> active)
    :> (testAddress TestOperation, zeroExtend <$> operation)
    :> (testAddress TestImage, zeroExtend . pack <$> image)
    :> (testAddress TestFirst, zeroExtend . pack <$> first)
    :> (testAddress TestCount, zeroExtend . pack <$> count)
    :> (testAddress TestSeed, seed)
    :> (testAddress TestCycles, pack <$> cycles)
    :> (testAddress TestDelay, pack <$> delay')
    :> (testAddress TestBeats, pack <$> beats)
    :> (testAddress TestWrong, pack <$> wrong)
    :> (testAddress TestSum, total)
    :> (testAddress TestWaiting0, waiting !! (0 :: Index 4))
    :> (testAddress TestWaiting1, waiting !! (1 :: Index 4))
    :> (testAddress TestWaiting2, waiting !! (2 :: Index 4))
    :> (testAddress TestWaiting3, waiting !! (3 :: Index 4))
    :> Nil

  -- ---------------------------------------------------------------------------------------------------------
  -- Filling

  fillLeft = register 0 ((\s f n accepted old -> if s && f then n else if accepted && old /= 0 then old - 1 else old)
                         <$> start <*> is Fill <*> count <*> writeAccepted memory <*> fillLeft) :: Signal dom (Unsigned 22)
  fillPlace = register 0 ((\s a accepted old -> if s then a else if accepted then old + 1 else old)
                          <$> start <*> first <*> writeAccepted memory <*> fillPlace)
  writes = (\n a s -> if n == 0 then Nothing else Just (Write a maxBound (patternAt s a))) <$> fillLeft <*> fillPlace <*> seed

  -- ---------------------------------------------------------------------------------------------------------
  -- Reading, with the reader of the model

  job = (\s r c a n -> if
    | s && r    -> Just (Range a n)
    | s && c    -> Just (Cache (truncateB a) (truncateB n))
    | otherwise -> Nothing) <$> start <*> is ReadRange <*> is ReadCache <*> first <*> count
  (memory, masters, errors) = memoryPorts image (Requests (reader job (burstAccepted memory)) arrived writes) ports
  arrived = isJust <$> incoming memory

  -- A cache read is K and then V: one beat of scales for each 32 positions, and two beats for each position.
  expected = register 0 ((\c n -> if c then 2 * ((n `shiftR` 5) + 1 + 2 * (n + 1)) else n) <$> is ReadCache <*> count) :: Signal dom (Unsigned 22)

  -- "Underway" ends with the last beat. Checking takes a few cycles more.
  underway = register False ((\s e u -> s || (u && not e)) <$> start <*> over <*> underway)
  over = (\u f s n b a l w -> u && not s && (if f then l == 0 && w else a && b + 1 == resize n))
         <$> underway <*> is Fill <*> start <*> expected <*> beats <*> arrived <*> fillLeft <*> settled
  -- A write that was accepted in the last cycle is not counted as open yet.
  settled = (\w l -> w && l == 0) <$> written memory <*> register 0 fillLeft
  ended = flagDelay d10 ((&&) <$> underway <*> over)

  beat = delay 0 (fromMaybe 0 <$> incoming memory)
  fresh = register False arrived
  place = register 0 ((\s a f old -> if s then a else if f then old + 1 else old) <$> start <*> first <*> fresh <*> place)
  differences :: Signal dom (Vec 16 Bool)
  differences = register (repeat False) ((\f r b a s -> if f && r then zipWith (/=) (wordsOf b) (wordsOf (patternAt s a)) else repeat False)
                                         <$> fresh <*> is ReadRange <*> beat <*> place <*> seed)
  wordsOf :: Beat -> Vec 16 (BitVector 32)
  wordsOf = unpack

  total = register 0 ((\s e v old -> if s then 0 else if e then old + v else old) <$> start <*> flagDelay d4 fresh <*> sumOfWords <*> total)
  sumOfWords = fmap head (halved (halved (halved (halved (wordsOf <$> beat)))))
  halved :: KnownNat n => Signal dom (Vec (n * 2) (BitVector 32)) -> Signal dom (Vec n (BitVector 32))
  halved = delay (repeat 0) . fmap (map (fold (+)) . unconcat d2)

  waiting = zipWith waitingOf ports masters
  waitingOf port master = pack <$> counter (register False ((\n m -> n /= 0 && not (rvalid m)) <$> open <*> port))
   where
    open = register 0 ((\i o n -> n + (if arvalid o && arready i then resize (arlen o) + 1 else 0) - (if rvalid i then 1 else 0))
                       <$> port <*> master <*> open) :: Signal dom (Unsigned 10)

{-# ANN memoryTestTop
  (Synthesize
    { t_name   = "memory_test"
    , t_inputs =
        [ PortName "clk", PortName "rst"
        , PortProduct "s_axi" [ PortName "awaddr", PortName "awvalid", PortName "wdata", PortName "wstrb", PortName "wvalid", PortName "bready"
                              , PortName "araddr", PortName "arvalid", PortName "rready" ]
        , PortProduct "m0_axi" [ PortName "arready", PortName "rdata", PortName "rresp", PortName "rlast", PortName "rvalid", PortName "awready", PortName "wready", PortName "bresp", PortName "bvalid" ]
        , PortProduct "m1_axi" [ PortName "arready", PortName "rdata", PortName "rresp", PortName "rlast", PortName "rvalid", PortName "awready", PortName "wready", PortName "bresp", PortName "bvalid" ]
        , PortProduct "m2_axi" [ PortName "arready", PortName "rdata", PortName "rresp", PortName "rlast", PortName "rvalid", PortName "awready", PortName "wready", PortName "bresp", PortName "bvalid" ]
        , PortProduct "m3_axi" [ PortName "arready", PortName "rdata", PortName "rresp", PortName "rlast", PortName "rvalid", PortName "awready", PortName "wready", PortName "bresp", PortName "bvalid" ]
        ]
    , t_output = PortProduct ""
        [ PortProduct "s_axi" [ PortName "awready", PortName "wready", PortName "bresp", PortName "bvalid", PortName "arready", PortName "rdata", PortName "rresp", PortName "rvalid" ]
        , PortProduct "m0_axi" [ PortName "araddr", PortName "arlen", PortName "arsize", PortName "arburst", PortName "arcache", PortName "arprot", PortName "arvalid", PortName "rready"
                               , PortName "awaddr", PortName "awlen", PortName "awsize", PortName "awburst", PortName "awcache", PortName "awprot", PortName "awvalid"
                               , PortName "wdata", PortName "wstrb", PortName "wlast", PortName "wvalid", PortName "bready" ]
        , PortProduct "m1_axi" [ PortName "araddr", PortName "arlen", PortName "arsize", PortName "arburst", PortName "arcache", PortName "arprot", PortName "arvalid", PortName "rready"
                               , PortName "awaddr", PortName "awlen", PortName "awsize", PortName "awburst", PortName "awcache", PortName "awprot", PortName "awvalid"
                               , PortName "wdata", PortName "wstrb", PortName "wlast", PortName "wvalid", PortName "bready" ]
        , PortProduct "m2_axi" [ PortName "araddr", PortName "arlen", PortName "arsize", PortName "arburst", PortName "arcache", PortName "arprot", PortName "arvalid", PortName "rready"
                               , PortName "awaddr", PortName "awlen", PortName "awsize", PortName "awburst", PortName "awcache", PortName "awprot", PortName "awvalid"
                               , PortName "wdata", PortName "wstrb", PortName "wlast", PortName "wvalid", PortName "bready" ]
        , PortProduct "m3_axi" [ PortName "araddr", PortName "arlen", PortName "arsize", PortName "arburst", PortName "arcache", PortName "arprot", PortName "arvalid", PortName "rready"
                               , PortName "awaddr", PortName "awlen", PortName "awsize", PortName "awburst", PortName "awcache", PortName "awprot", PortName "awvalid"
                               , PortName "wdata", PortName "wstrb", PortName "wlast", PortName "wvalid", PortName "bready" ]
        , PortName "finished" ]
    }) #-}
{-# OPAQUE memoryTestTop #-}
memoryTestTop
  :: Clock System -> Reset System
  -> Signal System LiteIn
  -> Signal System MasterIn -> Signal System MasterIn -> Signal System MasterIn -> Signal System MasterIn
  -> ( Signal System LiteOut
     , Signal System MasterOut, Signal System MasterOut, Signal System MasterOut, Signal System MasterOut
     , Signal System Bool )
memoryTestTop clk rst bus a b c d = withClockResetEnable clk rst enableGen $
  let (answer, masters, interrupt) = memoryTest bus (a :> b :> c :> d :> Nil)
      port = (masters !!) :: Index 4 -> Signal System MasterOut
  in (answer, port 0, port 1, port 2, port 3, interrupt)
