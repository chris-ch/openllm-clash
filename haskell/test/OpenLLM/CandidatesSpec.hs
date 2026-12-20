module OpenLLM.CandidatesSpec (spec) where

import Clash.Prelude
import qualified Data.List as L
import Data.Maybe (catMaybes)
import OpenLLM.Candidates
import Test.Hspec
import Test.QuickCheck
import qualified Prelude as P

spec :: Spec
spec = describe "Candidate list" $
  it "keeps the 20 best in order, and the first one of equal logits" $
    withMaxSuccess 300 $ forAll (choose (0, 60)) $ \count ->
    forAll (elements [3, 30, 8388607]) $ \limit ->
    forAll (vectorOf 2 (vectorOf count (choose (-limit, limit)))) $ \logits -> forAll (vectorOf count (choose (1, 4))) $ \gaps ->
      let items ls = [Candidate t (P.fromInteger l) | (t, l) <- P.zip [0 ..] ls]
          -- Two lists, each after emptying.
          input = P.concat [(True, Nothing) : P.concat [(False, Just c) : P.replicate g (False, Nothing) | (c, g) <- P.zip (items ls) gaps] P.++ P.replicate 3 (False, Nothing) | ls <- logits]
          result = P.last (sampleN (P.length input + 1) (withClockResetEnable @System clockGen resetGen enableGen
            (let s = fromList ((False, Nothing) : input P.++ P.repeat (False, Nothing)) in candidates (P.fst <$> s) (P.snd <$> s))))
      in catMaybes (toList result) === P.take 20 (L.sortOn (negate . toInteger . logit) (items (P.last logits)))
