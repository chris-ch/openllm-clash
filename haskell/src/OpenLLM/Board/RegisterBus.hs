-- | Takes register accesses of the processor from the AXI-Lite port. All accesses are 32 bits.
module OpenLLM.Board.RegisterBus
  ( WordAddress, registerBus
  ) where

import Clash.Prelude
import OpenLLM.Board.Axi

-- | Byte address divided by 4.
type WordAddress = BitVector 10

data Reading = Waiting | Taking | Finding | Narrowing | Choosing | Showing
  deriving (Generic, NFDataX, Show, Eq)

registerBus
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom LiteIn
  -> Signal dom (BitVector 32)                          -- ^ content of the register to read, at most 2 cycles after its address
  -> ( Signal dom LiteOut
     , Signal dom (Maybe (WordAddress, BitVector 32))   -- ^ a write, for one cycle
     , Signal dom WordAddress )                         -- ^ the register to read
registerBus bus content = (answer, written, readAt)
 where
  -- Writing: address and data are taken together.
  writeEnable = register False ((\b t a -> liteAwvalid b && liteWvalid b && not t && not a) <$> bus <*> writeEnable <*> answering)
  answering = register False ((\b t a -> t || (a && not (liteBready b))) <$> bus <*> writeEnable <*> answering)
  written = (\b t -> if t then Just (slice d11 d2 (liteAwaddr b), liteWdata b) else Nothing) <$> bus <*> writeEnable

  -- Reading takes a few cycles, so that the choice between all registers can be spread out.
  reading = register Waiting ((\b s -> case s of
    Waiting  -> if liteArvalid b then Taking else Waiting
    Taking   -> Finding
    Finding  -> Narrowing
    Narrowing -> Choosing
    Choosing -> Showing
    Showing  -> if liteRready b then Waiting else Showing) <$> bus <*> reading)
  readAt = register 0 ((\b s a -> if s == Taking then slice d11 d2 (liteAraddr b) else a) <$> bus <*> reading <*> readAt) :: Signal dom WordAddress
  value = register 0 ((\s c old -> if s == Choosing then c else old) <$> reading <*> content <*> value)

  answer = (\t a s v -> LiteOut
    { liteAwready = t, liteWready = t, liteBresp = 0, liteBvalid = a
    , liteArready = s == Taking, liteRdata = v, liteRresp = 0, liteRvalid = s == Showing }) <$> writeEnable <*> answering <*> reading <*> value
