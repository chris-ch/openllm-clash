module InterfaceSpec (spec) where

import Interface (interface)
import Prelude
import Test.Hspec

spec :: Spec
spec = describe "Interface" $
  it "is exported in its current form (if not: make interface)" $
    readFile "../interface/interface.json" >>= (`shouldBe` interface)
