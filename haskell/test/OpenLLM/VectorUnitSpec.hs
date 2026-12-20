module OpenLLM.VectorUnitSpec (spec) where

import Clash.Prelude
import qualified Data.List as L
import Data.Maybe (catMaybes)
import qualified OpenLLM.Reference as Reference
import OpenLLM.Vectors (field, single, testVector, testVectors)
import OpenLLM.VectorUnit
import Test.Hspec
import Test.QuickCheck
import qualified Prelude as P

data Step
  = Input Group
  | Pause
  | Ready      -- ^ wait until no measurement is in progress
  deriving (Generic, NFDataX, Show)

-- | A complete vector operation.
data Job
  = Norm [Integer] [Integer]
  | Gate [Integer] [Integer]
  | Rotated [(Integer, Integer)] [(Integer, Integer)]  -- ^ pairs, and cos and sin for each
  | Sum [Integer] [Integer]
  deriving (Show)

chunks :: Int -> [a] -> [[a]]
chunks _ [] = []
chunks n xs = let (a, b) = L.splitAt n xs in a : chunks n b

groups :: Operation -> [Integer] -> [Integer] -> [Step]
groups op xs ys =
  [ Input (Group op (vec a) (vec b) (i == P.length xs `div` 4))
  | (i, a, b) <- L.zip3 [1 ..] (chunks 4 xs) (chunks 4 ys) ]
 where
  vec = L.foldr (\x r -> fromInteger x +>> r) (repeat 0)

flat :: [(a, a)] -> [a]
flat = P.concatMap (\(a, b) -> [a, b])

steps :: Job -> [Step]
steps job = case job of
  Norm xs ws -> [Ready] P.++ groups (Measurement size) xs xs P.++ [Ready] P.++ groups Normalisation xs ws
   where size = case P.length xs of { 128 -> Elements128; 256 -> Elements256; 512 -> Elements512; _ -> Elements2048 }
  Gate gs us -> groups Activation gs us
  Rotated ps cs -> groups Rotation (flat ps) (flat cs)
  Sum xs ys  -> groups Addition xs ys

expected :: ([Integer], [Integer], [Integer]) -> Job -> [Integer]
expected (lowTable, highTable, curve) job = case job of
  Norm xs ws -> Reference.rmsnorm (lowTable, highTable) xs ws
  Gate gs us -> P.zipWith (\g u -> Reference.saturatedTo 32 (Reference.rounded (Reference.silu curve g * u) 8)) gs us
  Rotated ps cs -> flat (P.zipWith Reference.rotated cs ps)
  Sum xs ys  -> P.zipWith (\x y -> Reference.saturatedTo 32 (x + y)) xs ys

-- | The results of each vector.
unitResults :: [Step] -> [[Integer]]
unitResults list = resultGroups (catMaybes (sampleN (P.length list + 32 * (1 + P.length [() | Ready <- list]) + 20) output))
 where
  resultGroups [] = []
  resultGroups rs = case L.break P.snd rs of
    (earlier, end : rest) -> P.concatMap (P.map toInteger . toList . P.fst) (earlier P.++ [end]) : resultGroups rest
    _ -> error "a vector without an end"
  output = withClockResetEnable clockGen resetGen enableGen harness
  harness :: HiddenClockResetEnable System => Signal System (Maybe (Vec 4 (Signed 32), Bool))
  harness = o
   where
    (ready, o) = vectorUnit input
    waiting = register (Pause : list) (next <$> ready <*> waiting)
    next False w@(Ready : _) = w
    next _ w = P.drop 1 w
    input = (\case { (Input g : _) -> Just g; _ -> Nothing }) <$> waiting

withGaps :: [Step] -> Gen [Step]
withGaps xs = P.concat <$> P.mapM (\x -> do { n <- frequency [(6, pure 0), (1, choose (1, 3))]; pure (P.replicate n Pause P.++ [x]) }) xs

spec :: Spec
spec = describe "Vector unit" $ do
  table <- runIO (testVector "tables")
  norms <- runIO (testVectors "rmsnorm")
  silus <- runIO (testVector "silu")
  turns <- runIO (testVectors "rotary")
  let lowTable = field "rsqrt_1_to_2" table
      highTable = field "rsqrt_2_to_4" table
      curve = field "silu" table
      expectation jobs list = unitResults list === P.map (expected (lowTable, highTable, curve)) jobs

  it "has the tables of the Python model" $ do
    let differences t = P.zipWith (-) (P.drop 1 t) t
        ints f = P.map f (toList rootTable)
        silu' f = P.map f (toList siluTable)
    ints (toInteger . P.fst) `shouldBe` P.take 256 lowTable P.++ P.take 256 highTable
    ints (toInteger . P.snd) `shouldBe` P.map negate (differences lowTable P.++ differences highTable)
    silu' (toInteger . P.fst) `shouldBe` P.take 512 curve
    silu' (toInteger . P.snd) `shouldBe` differences curve

  it "reproduces the normalised vectors of the Python model" $ do
    P.length norms `shouldBe` 6
    unitResults (P.concat [steps (Norm (field "x" c) (field "weight" c)) | c <- norms]) `shouldBe` P.map (field "y") norms

  it "reproduces the SiLU values of the Python model" $ do
    let n = P.length (field "x" silus) `div` 4 * 4
        lastFour = P.take 4 . P.reverse
        xs = P.take n (field "x" silus) P.++ lastFour (field "x" silus)
        ys = P.take n (field "y" silus) P.++ lastFour (field "y" silus)
    unitResults (steps (Gate xs (P.map (const 256) xs))) `shouldBe` [ys]

  it "reproduces the rotated vectors of the Python model" $ do
    P.map (single "position") turns `shouldBe` [0, 1, 4]
    let pairs v = let (a, b) = L.splitAt 64 v in P.zip a b
    unitResults (P.concat [steps (Rotated (pairs (field "x" c)) (P.zip (field "cos" c) (field "sin" c))) | c <- turns])
      `shouldBe` [flat (pairs (field "y" c)) | c <- turns]

  it "computes any sequence of operations without pauses in between" $
    withMaxSuccess 100 $ forAll (choose (1, 5)) $ \count -> forAll (vectorOf count anyJob) $ \jobs ->
      expectation jobs (P.concatMap steps jobs)

  it "computes any sequence of operations with gaps" $
    withMaxSuccess 60 $ forAll (choose (1, 5)) $ \count -> forAll (vectorOf count anyJob) $ \jobs ->
      forAll (withGaps (P.concatMap steps jobs)) $ \list -> expectation jobs list

  it "survives the largest possible vector" $ do
    let job = Norm (P.replicate 2048 (-(2 P.^ (31 :: Int)))) (P.replicate 2048 (2 P.^ (31 :: Int) - 1))
    unitResults (steps job) `shouldBe` [expected (lowTable, highTable, curve) job]
 where
  anyJob = oneof
    [ Norm <$> numbers 128 <*> numbers 128
    , Norm <$> numbers 256 <*> numbers 256
    , Norm <$> numbers 512 <*> numbers 512
    , sized' (\n -> Gate <$> oneof [numbers n, vectorOf n (choose (-1100000, 1100000))] <*> numbers n)
    , sized' (\n -> Rotated <$> (P.zip <$> numbers (n `div` 2) <*> numbers (n `div` 2)) <*> vectorOf (n `div` 2) turn)
    , sized' (\n -> Sum <$> numbers n <*> numbers n) ]
  sized' f = choose (1, 16) >>= f . (4 *)
  turn = (,) <$> choose (-16384, 16384) <*> choose (-16384, 16384)
  -- Vectors of any magnitude, with some values at its limits.
  numbers :: Int -> Gen [Integer]
  numbers n = do
    size <- choose (0, 31 :: Int)
    let limit = 2 P.^ size :: Integer
    vectorOf n (frequency [(8, choose (-limit, limit - 1)), (1, pure (-limit)), (1, pure (limit - 1))])
