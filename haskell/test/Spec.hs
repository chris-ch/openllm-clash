module Spec (main) where

import Clash.Prelude

import Test.Hspec
import qualified LLaMa2.Layer.TransformerLayerSpec (spec)
import qualified LLaMa2.Numeric.OperationsSpec (spec)
import qualified LLaMa2.Numeric.RmsNormSeqSpec (spec)
import qualified LLaMa2.Layer.TransformerLayer.ControlOneHeadSpec (spec)
import qualified OpenLLM.AttentionHeadSpec (spec)
import qualified OpenLLM.BoardSpec (spec)
import qualified OpenLLM.CandidatesSpec (spec)
import qualified OpenLLM.EngineSpec (spec)
import qualified OpenLLM.ExponentialSpec (spec)
import qualified OpenLLM.QuantiserSpec (spec)
import qualified OpenLLM.TransformerSpec (spec)
import qualified OpenLLM.ValueSumSpec (spec)
import qualified OpenLLM.VectorUnitSpec (spec)
import qualified Simulation.AxiWriteMasterSpec (spec)
import qualified Simulation.DRAMBackedAxiSlaveSpec  (spec)
import qualified LLaMa2.Memory.WeightsLayoutSpec (spec)
import qualified LLaMa2.Layer.Attention.QKVProjectionSpec (spec)
import qualified LLaMa2.Decoder.DecoderSpec (spec)
import qualified LLaMa2.Decoder.DataFlowControllerSpec (spec)
import qualified LLaMa2.Memory.WeightsLayoutRoundtripSpec (spec)
import qualified LLaMa2.Layer.Attention.WeightLoaderSpec (spec)
import qualified LLaMa2.Layer.Attention.WeightLoaderDebugSpec (spec)


main :: IO ()
main = hspec $ do
  OpenLLM.AttentionHeadSpec.spec
  OpenLLM.BoardSpec.spec
  OpenLLM.CandidatesSpec.spec
  OpenLLM.EngineSpec.spec
  OpenLLM.ExponentialSpec.spec
  OpenLLM.QuantiserSpec.spec
  OpenLLM.TransformerSpec.spec
  OpenLLM.ValueSumSpec.spec
  OpenLLM.VectorUnitSpec.spec
  LLaMa2.Layer.TransformerLayerSpec.spec
  LLaMa2.Layer.TransformerLayer.ControlOneHeadSpec.spec
  LLaMa2.Numeric.OperationsSpec.spec
  LLaMa2.Numeric.RmsNormSeqSpec.spec
  Simulation.AxiWriteMasterSpec.spec
  Simulation.DRAMBackedAxiSlaveSpec.spec

  LLaMa2.Memory.WeightsLayoutSpec.spec
  LLaMa2.Layer.Attention.QKVProjectionSpec.spec
  LLaMa2.Decoder.DecoderSpec.spec
  LLaMa2.Decoder.DataFlowControllerSpec.spec
  LLaMa2.Layer.Attention.WeightLoaderSpec.spec
  LLaMa2.Memory.WeightsLayoutRoundtripSpec.spec
  LLaMa2.Layer.Attention.WeightLoaderDebugSpec.spec
