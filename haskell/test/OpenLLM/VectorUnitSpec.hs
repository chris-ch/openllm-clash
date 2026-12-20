module OpenLLM.VectorUnitSpec (spec) where

import Clash.Prelude
import qualified Data.List as L
import Data.Maybe (catMaybes)
import qualified OpenLLM.Reference as Reference
import OpenLLM.Vectors (field, readVectors, single)
import OpenLLM.VectorUnit
import Test.Hspec
import Test.QuickCheck
import qualified Prelude as P

data Step
  = Send Group
  | Pause
  | Ready      -- ^ wait until no measurement is in progress
  deriving (Generic, NFDataX, Show)

-- | A complete vector operation.
data Job
  = Norm [Integer] [Integer]
  | Gate [Integer] [Integer]
  | Turn [(Integer, Integer)] [(Integer, Integer)]  -- ^ pairs, and cos and sin for each
  | Sum [Integer] [Integer]
  deriving (Show)

chunks :: Int -> [a] -> [[a]]
chunks _ [] = []
chunks n xs = let (a, b) = L.splitAt n xs in a : chunks n b

groups :: Operation -> [Integer] -> [Integer] -> [Step]
groups op xs ys =
  [ Send (Group op (vec a) (vec b) (i == P.length xs `div` 4))
  | (i, a, b) <- L.zip3 [1 ..] (chunks 4 xs) (chunks 4 ys) ]
 where
  vec = L.foldr (\x r -> fromInteger x +>> r) (repeat 0)

flat :: [(a, a)] -> [a]
flat = P.concatMap (\(a, b) -> [a, b])

steps :: Job -> [Step]
steps job = case job of
  Norm xs ws -> [Ready] P.++ groups (Measure size) xs xs P.++ [Ready] P.++ groups Normalise xs ws
   where size = case P.length xs of { 128 -> Elements128; 256 -> Elements256; 512 -> Elements512; _ -> Elements2048 }
  Gate gs us -> groups Activate gs us
  Turn ps cs -> groups Rotate (flat ps) (flat cs)
  Sum xs ys  -> groups Add xs ys

expected :: ([Integer], [Integer], [Integer]) -> Job -> [Integer]
expected (low, high, curve) job = case job of
  Norm xs ws -> Reference.rmsnorm (low, high) xs ws
  Gate gs us -> P.zipWith (\g u -> Reference.sat 32 (Reference.rnd (Reference.silu curve g * u) 8)) gs us
  Turn ps cs -> flat (P.zipWith Reference.rotate cs ps)
  Sum xs ys  -> P.zipWith (\x y -> Reference.sat 32 (x + y)) xs ys

-- | The results of each vector.
run :: [Step] -> [[Integer]]
run list = split (catMaybes (sampleN (P.length list + 32 * (1 + P.length [() | Ready <- list]) + 20) output))
 where
  split [] = []
  split rs = case L.break P.snd rs of
    (before, end : rest) -> P.concatMap (P.map toInteger . toList . P.fst) (before P.++ [end]) : split rest
    _ -> error "a vector without an end"
  output = withClockResetEnable clockGen resetGen enableGen loop
  loop :: HiddenClockResetEnable System => Signal System (Maybe (Vec 4 (Signed 32), Bool))
  loop = o
   where
    (ready, o) = vectorUnit input
    waiting = register (Pause : list) (next <$> ready <*> waiting)
    next False w@(Ready : _) = w
    next _ w = P.drop 1 w
    input = (\case { (Send g : _) -> Just g; _ -> Nothing }) <$> waiting

withGaps :: [Step] -> Gen [Step]
withGaps xs = P.concat <$> P.mapM (\x -> do { n <- frequency [(6, pure 0), (1, choose (1, 3))]; pure (P.replicate n Pause P.++ [x]) }) xs

spec :: Spec
spec = describe "Vector unit" $ do
  table <- runIO (P.head <$> readVectors "tables")
  norms <- runIO (readVectors "rmsnorm")
  silus <- runIO (P.head <$> readVectors "silu")
  turns <- runIO (readVectors "rotary")
  let low = field "rsqrt_1_to_2" table
      high = field "rsqrt_2_to_4" table
      curve = field "silu" table
      check jobs list = run list === P.map (expected (low, high, curve)) jobs

  it "has the tables of the Python model" $ do
    let differences t = P.zipWith (-) (P.drop 1 t) t
        ints f = P.map f (toList rootTable)
        silu' f = P.map f (toList siluTable)
    ints (toInteger . P.fst) `shouldBe` P.take 256 low P.++ P.take 256 high
    ints (toInteger . P.snd) `shouldBe` P.map negate (differences low P.++ differences high)
    silu' (toInteger . P.fst) `shouldBe` P.take 512 curve
    silu' (toInteger . P.snd) `shouldBe` differences curve

  it "reproduces the normalised vectors of the Python model" $ do
    P.length norms `shouldBe` 6
    run (P.concat [steps (Norm (field "x" c) (field "weight" c)) | c <- norms]) `shouldBe` P.map (field "y") norms

  it "reproduces the SiLU values of the Python model" $ do
    let n = P.length (field "x" silus) `div` 4 * 4
        pick = P.take 4 . P.reverse
        xs = P.take n (field "x" silus) P.++ pick (field "x" silus)
        ys = P.take n (field "y" silus) P.++ pick (field "y" silus)
    run (steps (Gate xs (P.map (const 256) xs))) `shouldBe` [ys]

  it "reproduces the rotated vectors of the Python model" $ do
    P.map (single "position") turns `shouldBe` [0, 1, 4]
    let pairs v = let (a, b) = L.splitAt 64 v in P.zip a b
    run (P.concat [steps (Turn (pairs (field "x" c)) (P.zip (field "cos" c) (field "sin" c))) | c <- turns])
      `shouldBe` [flat (pairs (field "y" c)) | c <- turns]

  it "computes any sequence of operations without pauses in between" $
    withMaxSuccess 100 $ forAll (choose (1, 5)) $ \count -> forAll (vectorOf count anyJob) $ \jobs ->
      check jobs (P.concatMap steps jobs)

  it "computes any sequence of operations with gaps" $
    withMaxSuccess 60 $ forAll (choose (1, 5)) $ \count -> forAll (vectorOf count anyJob) $ \jobs ->
      forAll (withGaps (P.concatMap steps jobs)) $ \list -> check jobs list

  it "survives the largest possible vector" $ do
    let job = Norm (P.replicate 2048 (-2 P.^ (31 :: Int))) (P.replicate 2048 (2 P.^ (31 :: Int) - 1))
    run (steps job) `shouldBe` [expected (low, high, curve) job]
 where
  anyJob = oneof
    [ Norm <$> numbers 128 <*> numbers 128
    , Norm <$> numbers 256 <*> numbers 256
    , Norm <$> numbers 512 <*> numbers 512
    , sized' (\n -> Gate <$> oneof [numbers n, vectorOf n (choose (-1100000, 1100000))] <*> numbers n)
    , sized' (\n -> Turn <$> (P.zip <$> numbers (n `div` 2) <*> numbers (n `div` 2)) <*> vectorOf (n `div` 2) turn)
    , sized' (\n -> Sum <$> numbers n <*> numbers n) ]
  sized' f = choose (1, 16) >>= f . (4 *)
  turn = (,) <$> choose (-16384, 16384) <*> choose (-16384, 16384)
  -- Vectors of any magnitude, with some values at its limits.
  numbers :: Int -> Gen [Integer]
  numbers n = do
    size <- choose (0, 31 :: Int)
    let limit = 2 P.^ size :: Integer
    vectorOf n (frequency [(8, choose (-limit, limit - 1)), (1, pure (-limit)), (1, pure (limit - 1))])
