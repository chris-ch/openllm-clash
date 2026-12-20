-- | The registers through which the processor controls the model. Addresses are in bytes; all accesses are 32 bits.
--
-- > 0x000  identification, 0x4F4C4C4D ("OLLM")
-- > 0x004  version of this register map, 1
-- > 0x008  control: write 1 to start a token. Ignored while busy.
-- > 0x00C  status: bit 0 busy, bit 1 finished, bit 2 read error, bit 3 write error. Write 2 to clear "finished".
-- > 0x010  token
-- > 0x014  position
-- > 0x018  options: bit 0 compute the candidates, bits 12 to 8 number of layers (28)
-- > 0x01C  start of the model image in memory, divided by 4,096
-- > 0x020  clock cycles of the last token
-- > 0x024  beats of 64 bytes read for the last token
-- > 0x100  20 candidates, best first, 8 bytes each: bit 31 valid and the token, then the logit (signed, 8 fraction bits)
module OpenLLM.Board.Registers
  ( registers
  ) where

import Clash.Prelude
import Data.Maybe (isJust)
import OpenLLM.Board.Axi
import OpenLLM.Board.MemoryPorts (Page, PortErrors(..))
import OpenLLM.Candidates (Candidate(..))
import OpenLLM.Transformer.Transformer (Start(..))

data Reading = Waiting | Taking | Finding | Choosing | Showing
  deriving (Generic, NFDataX, Show, Eq)

registers
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom LiteIn
  -> Signal dom Bool                        -- ^ the model is busy
  -> Signal dom Bool                        -- ^ the model takes a beat from memory
  -> Signal dom PortErrors
  -> Signal dom (Vec 20 (Maybe Candidate))
  -> ( Signal dom LiteOut
     , Signal dom (Maybe Start)
     , Signal dom Page
     , Signal dom Bool )                    -- ^ interrupt: finished
registers bus busy taken errors best = (answer, start, image, finished)
 where
  -- Writing: address and data are taken together.
  writeEnable = register False ((\b t a -> liteAwvalid b && liteWvalid b && not t && not a) <$> bus <*> writeEnable <*> answering)
  answering = register False ((\b t a -> t || (a && not (liteBready b))) <$> bus <*> writeEnable <*> answering)
  written = (\b t -> if t then Just (slice d11 d2 (liteAwaddr b), liteWdata b) else Nothing) <$> bus <*> writeEnable
  field :: NFDataX a => BitVector 10 -> a -> (BitVector 32 -> a) -> Signal dom a
  field picker initial from = r
   where r = register initial ((\w old -> case w of { Just (a, v) | a == picker -> from v; _ -> old }) <$> written <*> r)

  token' = field 4 0 (unpack . truncateB) :: Signal dom (Unsigned 18)
  position' = field 5 0 (unpack . truncateB) :: Signal dom (Unsigned 13)
  options = field 6 (28, True) (\v -> (unpack (slice d12 d8 v), testBit v 0)) :: Signal dom (Unsigned 5, Bool)
  image = field 7 0 (unpack . truncateB) :: Signal dom Page

  -- The model reports busy from the cycle after the start.
  start = register Nothing ((\w a t p (n, c) -> case w of { Just (2, v) | testBit v 0 && not a -> Just (Start t p c n); _ -> Nothing })
                            <$> written <*> active <*> token' <*> position' <*> options)
  active = register False ((\w a s b was -> (case w of { Just (2, v) -> testBit v 0; _ -> False }) || (a && (isJust s || b || not was)))
                           <$> written <*> active <*> start <*> busy <*> begun)
  begun = register False ((\a b e -> a && (b || e)) <$> active <*> busy <*> begun)
  ended = (\a b e -> a && e && not b) <$> active <*> busy <*> begun
  finished = register False ((\w s e old -> case w of
      _ | e         -> True
        | isJust s  -> False
      Just (3, v) | testBit v 1 -> False
      _ -> old) <$> written <*> start <*> ended <*> finished)

  counter :: Signal dom Bool -> Signal dom (Unsigned 32)
  counter event = n where n = register 0 ((\s e v -> if isJust s then 0 else if e then v + 1 else v) <$> start <*> event <*> n)
  cycles = counter active
  beats = counter (register False taken)

  -- Reading takes a few cycles, so that the choice between all registers can be spread out.
  reading = register Waiting ((\b s -> case s of
    Waiting  -> if liteArvalid b then Taking else Waiting
    Taking   -> Finding
    Finding  -> Choosing
    Choosing -> Showing
    Showing  -> if liteRready b then Waiting else Showing) <$> bus <*> reading)
  readAt = register 0 ((\b s a -> if s == Taking then slice d11 d2 (liteAraddr b) else a) <$> bus <*> reading <*> readAt) :: Signal dom (BitVector 10)
  candidate = register Nothing ((\a l -> l !! (unpack (slice d5 d1 a) :: Unsigned 5)) <$> readAt <*> (padded <$> best)) :: Signal dom (Maybe Candidate)
  padded :: Vec 20 (Maybe Candidate) -> Vec 32 (Maybe Candidate)
  padded l = l ++ repeat Nothing
  plain = register 0 ((\a t p (n, c) i y (PortErrors r w) f k b -> case a of
    0 -> 0x4F4C4C4D
    1 -> 1
    3 -> 0 ++# pack w ++# pack r ++# pack f ++# pack y
    4 -> zeroExtend (pack t)
    5 -> zeroExtend (pack p)
    6 -> 0 ++# pack n ++# (0 :: BitVector 7) ++# pack c
    7 -> zeroExtend (pack i)
    8 -> pack k
    9 -> pack b
    _ -> 0) <$> readAt <*> token' <*> position' <*> options <*> image <*> active <*> errors <*> finished <*> cycles <*> beats) :: Signal dom (BitVector 32)
  value = register 0 ((\s a v c old -> if s /= Choosing then old else
    if slice d9 d6 a /= 1 then v else case c of
      Nothing -> 0
      Just (Candidate t l) | testBit a 0 -> pack (resize l :: Signed 32)
                           | otherwise   -> 1 ++# (0 :: BitVector 13) ++# pack t) <$> reading <*> readAt <*> plain <*> candidate <*> value)

  answer = (\t a s v -> LiteOut
    { liteAwready = t, liteWready = t, liteBresp = 0, liteBvalid = a
    , liteArready = s == Taking, liteRdata = v, liteRresp = 0, liteRvalid = s == Showing }) <$> writeEnable <*> answering <*> reading <*> value
