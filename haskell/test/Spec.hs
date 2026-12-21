module Spec (main) where

import Clash.Prelude

import Test.Hspec
import qualified InterfaceSpec (spec)
import qualified OpenLLM.AttentionHeadSpec (spec)
import qualified OpenLLM.BoardSpec (spec)
import qualified OpenLLM.CandidatesSpec (spec)
import qualified OpenLLM.EngineSpec (spec)
import qualified OpenLLM.ExponentialSpec (spec)
import qualified OpenLLM.QuantiserSpec (spec)
import qualified OpenLLM.SamplerSpec (spec)
import qualified OpenLLM.TransformerSpec (spec)
import qualified OpenLLM.ValueSumSpec (spec)
import qualified OpenLLM.VectorUnitSpec (spec)

main :: IO ()
main = hspec $ do
  InterfaceSpec.spec
  OpenLLM.AttentionHeadSpec.spec
  OpenLLM.BoardSpec.spec
  OpenLLM.CandidatesSpec.spec
  OpenLLM.EngineSpec.spec
  OpenLLM.ExponentialSpec.spec
  OpenLLM.QuantiserSpec.spec
  OpenLLM.SamplerSpec.spec
  OpenLLM.TransformerSpec.spec
  OpenLLM.ValueSumSpec.spec
  OpenLLM.VectorUnitSpec.spec
