-- | The AXI signals at the edge of the design, with the names of the standard.
module OpenLLM.Board.Axi
  ( MasterOut(..), MasterIn(..), LiteIn(..), LiteOut(..)
  ) where

import Clash.Prelude

-- | One 128-bit memory port, as seen from the design.
data MasterOut = MasterOut
  { araddr  :: Unsigned 40
  , arlen   :: Unsigned 8   -- ^ beats - 1
  , arsize  :: BitVector 3
  , arburst :: BitVector 2
  , arcache :: BitVector 4
  , arprot  :: BitVector 3
  , arvalid :: Bool
  , rready  :: Bool
  , awaddr  :: Unsigned 40
  , awlen   :: Unsigned 8
  , awsize  :: BitVector 3
  , awburst :: BitVector 2
  , awcache :: BitVector 4
  , awprot  :: BitVector 3
  , awvalid :: Bool
  , wdata   :: BitVector 128
  , wstrb   :: BitVector 16
  , wlast   :: Bool
  , wvalid  :: Bool
  , bready  :: Bool
  } deriving (Generic, NFDataX, Show, Eq)

data MasterIn = MasterIn
  { arready :: Bool
  , rdata   :: BitVector 128
  , rresp   :: BitVector 2
  , rlast   :: Bool
  , rvalid  :: Bool
  , awready :: Bool
  , wready  :: Bool
  , bresp   :: BitVector 2
  , bvalid  :: Bool
  } deriving (Generic, NFDataX, Show, Eq)

-- | The 32-bit AXI-Lite port through which the processor reaches the registers.
data LiteIn = LiteIn
  { liteAwaddr  :: BitVector 12
  , liteAwvalid :: Bool
  , liteWdata   :: BitVector 32
  , liteWstrb   :: BitVector 4
  , liteWvalid  :: Bool
  , liteBready  :: Bool
  , liteAraddr  :: BitVector 12
  , liteArvalid :: Bool
  , liteRready  :: Bool
  } deriving (Generic, NFDataX, Show, Eq)

data LiteOut = LiteOut
  { liteAwready :: Bool
  , liteWready  :: Bool
  , liteBresp   :: BitVector 2
  , liteBvalid  :: Bool
  , liteArready :: Bool
  , liteRdata   :: BitVector 32
  , liteRresp   :: BitVector 2
  , liteRvalid  :: Bool
  } deriving (Generic, NFDataX, Show, Eq)
