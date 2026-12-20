-- | The addresses and bits of the registers, for the hardware and for the software that uses them. `make interface`
-- exports them, see "Interface". The meaning of each register is in doc/qwen3-sizes.md.
module OpenLLM.Board.RegisterMap
  ( Register(..), WordAddress, wordAddress, byteAddress
  , identification, version, startBit, busyBit, finishedBit, readErrorBit, writeErrorBit, wantedBit, layersBit
  , candidateCount, validBit
  ) where

import Clash.Prelude

data Register
  = Identification
  | Version
  | Control
  | Status
  | Token
  | Position
  | Options
  | Image       -- ^ start of the model image, divided by 4,096
  | Cycles
  | Beats
  | Candidates  -- ^ the first of two registers for each candidate: its token, then its logit
  deriving (Show, Eq, Enum, Bounded)

-- | All accesses are 32 bits wide.
type WordAddress = BitVector 10

wordAddress :: Register -> WordAddress
wordAddress register' = case register' of
  Identification -> 0
  Version        -> 1
  Control        -> 2
  Status         -> 3
  Token          -> 4
  Position       -> 5
  Options        -> 6
  Image          -> 7
  Cycles         -> 8
  Beats          -> 9
  Candidates     -> 64  -- a multiple of 64

byteAddress :: Register -> Int
byteAddress = (4 *) . fromIntegral . wordAddress

-- | "OLLM"
identification :: BitVector 32
identification = 0x4F4C4C4D

-- | To be raised whenever existing software would no longer work.
version :: BitVector 32
version = 1

-- | Bits of 'Control', 'Status' and 'Options'. Writing a 1 to the finished bit clears it. The number of layers takes
-- 5 bits from its position on.
startBit, busyBit, finishedBit, readErrorBit, writeErrorBit, wantedBit, layersBit :: Int
startBit      = 0
busyBit       = 0
finishedBit   = 1
readErrorBit  = 2
writeErrorBit = 3
wantedBit     = 0
layersBit     = 8

candidateCount :: Int
candidateCount = 20

-- | Set in the token of a candidate if there is one.
validBit :: Int
validBit = 31
