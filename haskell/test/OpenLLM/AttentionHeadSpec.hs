module OpenLLM.AttentionHeadSpec (spec) where

import Clash.Prelude
import qualified Clash.Sized.Vector as V
import qualified Data.List as L
import Data.Maybe (catMaybes)
import OpenLLM.AttentionHead (HeadBeat(..), attentionWithEngine)
import OpenLLM.Reference (attentionWeights, quantised, weightedValues)
import OpenLLM.Scores (KeyScale(..), QueryScale)
import OpenLLM.Vectors (field, single, testVector, testVectors)
import Test.Hspec
import Test.QuickCheck
import qualified Prelude as P

type Scaled = ([Integer], Integer, Int)

-- | Two queries, K and V.
type Job = ((Scaled, Scaled), [Scaled], [Scaled])

data Step
  = Query (Vec 2 QueryScale) (Index 2) (Vec 128 (Signed 8))  -- ^ only taken when the previous job is complete
  | Data (Maybe HeadBeat)
  deriving (Generic, NFDataX, Show)

chunks :: Int -> [a] -> [[a]]
chunks _ [] = []
chunks n xs = let (a, b) = L.splitAt n xs in a : chunks n b

beatsOf :: [Scaled] -> [HeadBeat]
beatsOf vs =
  [ HeadBeat (KeyScale (fromInteger m) (P.fromIntegral e) (i == 1) (i == P.length vs)) (pack' half)
  | (i, (v, m, e)) <- P.zip [1 ..] vs, half <- chunks 64 v ]
 where
  pack' = fromInteger . L.foldr (\x rest -> rest * 256 + x `mod` 256) 0

queryOf :: (Scaled, Scaled) -> [Step]
queryOf ((q0, m0, e0), (q1, m1, e1)) =
  [ Query scales i (V.unsafeFromList (P.map fromInteger (a P.++ b)))
  | (i, a, b) <- L.zip3 [0, 1] (chunks 64 q0) (chunks 64 q1) ]
 where
  scales = (fromInteger m0, P.fromIntegral e0) :> (fromInteger m1, P.fromIntegral e1) :> Nil

stepsOf :: Job -> [Step]
stepsOf (qs, ks, vs) = queryOf qs P.++ P.map (Data . Just) (beatsOf ks P.++ beatsOf vs)

-- | Results of both heads for each job.
unitResults :: [Step] -> Int -> [([Integer], [Integer])]
unitResults steps jobs =
  [ (P.map (toInteger . (!! (0 :: Index 2)) . P.snd) r, P.map (toInteger . (!! (1 :: Index 2)) . P.snd) r)
  | r <- chunks 128 (checked results) ]
 where
  checked r | P.map (P.fromIntegral . P.fst) r == P.concat (P.replicate (P.length r `div` 128) [0 .. 127 :: Int]) = r
            | otherwise = error "elements out of order"
  results = catMaybes (sampleN (P.length steps + 320 * jobs + 20) output)
  output = withClockResetEnable clockGen resetGen enableGen harness
  harness :: HiddenClockResetEnable System => Signal System (Maybe (Index 128, Vec 2 (Signed 32)))
  harness = o
   where
    (ready, o) = attentionWithEngine scales queryWrite input
    waiting = register steps ((\r w -> if r then P.drop 1 w else w) <$> ready <*> waiting)
    scales = register (repeat (0, 0)) ((\w old -> case w of { (Query s _ _ : _) -> s; _ -> old }) <$> waiting <*> scales)
    queryWrite = (\r w -> case w of { (Query _ i q : _) | r -> Just (i, q); _ -> Nothing }) <$> ready <*> waiting
    input = (\case { (Data x : _) -> x; _ -> Nothing }) <$> waiting

withGaps :: [Step] -> Gen [Step]
withGaps xs = P.concat <$> P.mapM (\x -> do { n <- frequency [(4, pure 0), (1, choose (1, 3))]; pure (P.replicate n (Data Nothing) P.++ [x]) }) xs

spec :: Spec
spec = describe "Attention head" $ do
  cases <- runIO (testVectors "attention")
  table <- runIO (field "exp2" <$> testVector "tables")
  let expected ((q0, q1), ks, vs) = (one q0, one q1)
       where one q = weightedValues (attentionWeights table q ks) vs
      query c = (field "q" c, single "q_mantissa" c, P.fromInteger (single "q_exponent" c))
      scaled name c = L.zip3 (chunks 128 (field name c)) (field (name P.++ "_mantissa") c)
                             (P.map P.fromInteger (field (name P.++ "_exponent") c))
      jobOf a b = ((query a, query b), scaled "k" a, scaled "v" a)

  it "reproduces two query heads of the Python model" $ do
    [short, a, b] <- pure cases
    P.map (P.length . field "k_mantissa") [short, a] `shouldSatisfy` P.all (> 4)
    field "k" a `shouldBe` field "k" b
    unitResults (P.concatMap stepsOf [jobOf short short, jobOf a b]) 2
      `shouldBe` [(field "y" short, field "y" short), (field "y" a, field "y" b)]

  it "handles a full context of 8,192 positions" $ do
    -- 48 real vectors again and again, with scales that make every score different.
    [_, a, b] <- pure cases
    let longer vs = [(v, 1024 + (m + 7 * i) `mod` 1024, e) | (i, (v, m, e)) <- P.zip [0 .. 8191] (P.cycle vs)]
        job = ((query a, query b), longer (scaled "k" a), longer (scaled "v" a))
    unitResults (stepsOf job) 1 `shouldBe` [expected job]

  it "computes random heads, with gaps and one after the other" $
    withMaxSuccess 60 $ forAll (choose (1, 3)) $ \count -> forAll (vectorOf count anyJob) $ \jobs ->
      forAll (withGaps (P.concatMap stepsOf jobs)) $ \steps ->
        unitResults steps count === P.map expected jobs
 where
  anyJob = do
    positions <- choose (1, 12)
    -- Realistic sizes: queries and keys leave an RMSNorm, so their elements are around 1 in S16.16.
    q0 <- vector' 18
    q1 <- vector' 17
    size <- choose (12, 19)
    ks <- vectorOf positions (vector' size)
    width <- choose (2, 30)
    vs <- vectorOf positions (vector' width)
    pure ((quantised 16 q0, quantised 16 q1), P.map (quantised 11) ks, P.map (quantised 11) vs)
  vector' :: Int -> Gen [Integer]
  vector' size = vectorOf 128 (toInteger <$> choose (-(2 P.^ size), 2 P.^ size - 1 :: Int))
