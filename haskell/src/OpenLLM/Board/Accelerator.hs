-- | The complete design for the FPGA: the model with its memory ports and registers. Everything outside is
-- standard AXI, so it connects directly to the processor.
module OpenLLM.Board.Accelerator
  ( accelerator, acceleratorTop
  ) where

import Clash.Prelude
import OpenLLM.Board.Axi
import OpenLLM.Board.MemoryPorts
import OpenLLM.Board.Registers
import OpenLLM.Transformer.Layout (Shape, qwen3)
import OpenLLM.Transformer.Transformer

accelerator
  :: HiddenClockResetEnable dom
  => Shape
  -> Signal dom LiteIn
  -> Vec 4 (Signal dom MasterIn)
  -> (Signal dom LiteOut, Vec 4 (Signal dom MasterOut), Signal dom Bool)
accelerator shape bus ports = (answer, masters, interrupt)
 where
  (busy, best, requests) = transformer shape start memory
  (memory, masters, errors) = memoryPorts image requests ports
  (answer, start, image, interrupt) = registers bus busy (taken requests) errors best

{-# ANN acceleratorTop
  (Synthesize
    { t_name   = "accelerator"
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
{-# OPAQUE acceleratorTop #-}
acceleratorTop
  :: Clock System -> Reset System
  -> Signal System LiteIn
  -> Signal System MasterIn -> Signal System MasterIn -> Signal System MasterIn -> Signal System MasterIn
  -> ( Signal System LiteOut
     , Signal System MasterOut, Signal System MasterOut, Signal System MasterOut, Signal System MasterOut
     , Signal System Bool )
acceleratorTop clk rst bus a b c d = withClockResetEnable clk rst enableGen $
  let (answer, masters, interrupt) = accelerator qwen3 bus (a :> b :> c :> d :> Nil)
      port = (masters !!) :: Index 4 -> Signal System MasterOut
  in (answer, port 0, port 1, port 2, port 3, interrupt)
