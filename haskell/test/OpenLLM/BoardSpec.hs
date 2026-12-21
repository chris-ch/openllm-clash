module OpenLLM.BoardSpec (spec) where

import Clash.Prelude hiding (generate)
import qualified Data.List as L
import Data.Maybe (catMaybes, isJust)
import OpenLLM.Board.Axi
import OpenLLM.Board.MemoryPorts
import OpenLLM.Board.MemoryTest
import OpenLLM.Board.RegisterMap (Operation(..), TestRegister(..), testAddress)
import OpenLLM.Board.Registers
import OpenLLM.Candidates (Candidate(..))
import OpenLLM.Engine.Engine (Beat)
import OpenLLM.Transformer.Layout (keyScalesAt, keysAt, valueScalesAt, valuesAt)
import OpenLLM.Transformer.Reader (Burst(..))
import OpenLLM.Transformer.Transformer
import Test.Hspec
import Test.QuickCheck (Gen, arbitraryBoundedIntegral, choose, generate, vectorOf)
import qualified Prelude as P

-- | One AXI port of the memory. It stops the test with an error when the design breaks a rule of AXI.
data Port = Port
  { reading  :: [(Int, Integer, Int)]          -- ^ cycles to wait, next address, beats left
  , shown    :: Maybe (BitVector 128, Bool)
  , places   :: [Integer]                      -- ^ write addresses without data
  , parts    :: [(BitVector 128, BitVector 16, Bool)]
  , answers  :: [Int]                          -- ^ cycles until each write is answered
  , stored   :: [(Integer, BitVector 128, BitVector 16)]
  , ready    :: (Bool, Bool, Bool)             -- ^ for a read address, a write address, write data
  , refused  :: (Maybe (Unsigned 40, Unsigned 8), Maybe (Unsigned 40), Maybe (BitVector 128, BitVector 16, Bool))
    -- ^ must still be offered
  , dice     :: Int
  }

instance NFDataX Port where
  deepErrorX = errorX
  hasUndefined = const False
  ensureSpine = id
  rnfX = const ()

-- | The content of the memory follows from the address.
contentOf :: Integer -> BitVector 128
contentOf a = P.fromInteger (a * 0x9E3779B97F4A7C15F39CC0605CEDC835 + 77)

-- | Latency, and whether to pause and answer later at random.
nextPort :: Int -> Bool -> Port -> MasterOut -> Port
nextPort latency pauses Port{..} m
  | isJust r && r /= ar || isJust a && a /= aw || isJust d && d /= w = error "a request changed before it was accepted"
  | arvalid m && crosses (araddr m) (arlen m) || awvalid m && crosses (awaddr m) (awlen m) = error "burst crosses 4 KiB or is not aligned"
  | arvalid m && (arsize m, arburst m) /= (4, 1) || awvalid m && (awsize m, awburst m, awlen m) /= (4, 1, 3) = error "wrong kind of burst"
  | not (rready m && bready m) = error "the memory has to wait"
  | P.or [l /= (i == (3 :: Int)) | (i, (_, _, l)) <- P.zip [0 ..] four] = error "wrong end of a write"
  | otherwise = dice' `seq` Port
      { reading = reading' P.++ [(latency + extra, toInteger (araddr m), P.fromIntegral (arlen m) + 1) | arvalid m && okR]
      , shown = shown', places = P.drop written places', parts = P.drop (4 * written) parts'
      , answers = waiting P.++ P.replicate written (latency + extra)
      , stored = stored P.++ [(at' + 16 * i, v, s) | written == 1, at' <- P.take 1 places', (i, (v, s, _)) <- P.zip [0 ..] four]
      , ready = (chance 64, chance 4096, chance 262144), dice = dice'
      , refused = (if okR then Nothing else ar, if okA then Nothing else aw, if okW then Nothing else w) }
 where
  (r, a, d) = refused
  (okR, okA, okW) = ready
  ar = if arvalid m then Just (araddr m, arlen m) else Nothing
  aw = if awvalid m then Just (awaddr m) else Nothing
  w = if wvalid m then Just (wdata m, wstrb m, wlast m) else Nothing
  crosses x n = toInteger x `mod` 4096 + 16 * (toInteger n + 1) > 4096 || toInteger x `mod` 16 /= 0
  dice' = (dice * 1103515245 + 12345) `mod` 2147483648
  chance salt = not pauses || (dice' `div` salt) `mod` 4 /= 0
  extra = if pauses then (dice' `div` 16) `mod` 60 else 0
  (shown', reading') = case [(P.max 0 (n - 1), x, k) | (n, x, k) <- reading] of
    ((0, x, k) : rest) | chance 1024 -> (Just (contentOf x, k == 1), [(0, x + 16, k - 1) | k > 1] P.++ rest)
    rest -> (Nothing, rest)
  places' = places P.++ [toInteger x | okA, Just x <- [aw]]
  parts' = parts P.++ [x | okW, Just x <- [w]]
  four = P.take 4 parts'
  written = if not (P.null places') && P.length four == 4 then 1 else 0
  waiting = P.map (P.max 0 . subtract 1) (if P.take 1 answers == [0] then P.drop 1 answers else answers)

portOutput :: Port -> MasterIn
portOutput Port{..} = MasterIn
  { arready = a, awready = b, wready = c, rvalid = isJust shown, rdata = maybe 0 P.fst shown, rlast = maybe False P.snd shown
  , rresp = 0, bresp = 0, bvalid = P.take 1 answers == [0] }
 where (a, b, c) = ready

memory4 :: HiddenClockResetEnable dom => Int -> Bool -> Vec 4 (Signal dom MasterOut) -> Vec 4 (Signal dom Port)
memory4 latency pauses = zipWith port (1 :> 22 :> 333 :> 4444 :> Nil)
 where port seed m = p where p = register (Port [] Nothing [] [] [] [] (False, False, False) (Nothing, Nothing, Nothing) seed) (nextPort latency pauses <$> p <*> m)

beatAt :: Integer -> Integer -> Beat
beatAt base a = pack (reverse (map (\i -> contentOf (base * 4096 + a * 64 + 16 * i)) (0 :> 1 :> 2 :> 3 :> Nil)))

randomBurst :: Gen Burst
randomBurst = do
  n <- P.max 1 . P.min 64 <$> choose (-20, 90 :: Int)
  block <- choose (0, 2 P.^ (20 :: Int) - 1 :: Int)
  from <- choose (0, 64 - n)
  pure (Burst (P.fromIntegral (block * 64 + from)) (P.fromIntegral n))

-- | Beats in the order in which they arrive, and the cycles this took.
beatsRead :: Int -> Bool -> Unsigned 28 -> [Burst] -> ([Beat], Int)
beatsRead latency pauses base bursts = (catMaybes outs, P.length outs)
 where
  total = P.sum (P.map (P.fromIntegral . beats) bursts) :: Int
  outs = untilAll total (P.take (200 * total + 5000) (sample (withClockResetEnable @System clockGen resetGen enableGen simulation)))
  untilAll 0 _ = []
  untilAll _ [] = error "the data never came"
  untilAll n (x : xs) = x : untilAll (if isJust x then n - 1 else n) xs
  simulation :: HiddenClockResetEnable System => Signal System (Maybe Beat)
  simulation = (\t b -> if t then b else Nothing) <$> beatTaken <*> incoming mem
   where
    list = register bursts ((\ok l -> if ok then P.drop 1 l else l) <$> burstAccepted mem <*> list)
    offered = (\case { (b : _) -> Just b; _ -> Nothing }) <$> list
    noise = register (99 :: Unsigned 31) ((\x -> x * 1103515245 + 12345) <$> noise)
    beatTaken = (\b x -> isJust b && (not pauses || slice d12 d10 x /= 0)) <$> incoming mem <*> noise
    (mem, outs', _) = memoryPorts (pure base) (Requests offered beatTaken (pure Nothing)) (map (fmap portOutput) ports)
    ports = memory4 latency pauses outs'

spec :: Spec
spec = describe "Board" $ do
  describe "memory ports" $ do
    it "deliver random bursts in order, with random delays and pauses" $ do
      bursts <- generate (vectorOf 400 randomBurst)
      base <- generate arbitraryBoundedIntegral
      let base' = base `div` 2
      P.fst (beatsRead 30 True base' bursts) == [beatAt (toInteger base') (toInteger a + i) | Burst a n <- bursts, i <- [0 .. toInteger n - 1]] `shouldBe` True

    it "read long stretches at nearly one beat per cycle, at a latency of 100 cycles" $ do
      let (found, cycles) = beatsRead 100 False 0x800000 [Burst (64 * i) 64 | i <- [0 .. 99]]
      P.putStrLn ("      6400 beats in " P.++ show cycles P.++ " cycles")
      P.length found `shouldBe` 6400
      cycles `shouldSatisfy` (< 6650)

    it "write each byte once, and report when everything is visible" $ do
      writes <- generate (vectorOf 60 (Write <$> arbitraryBoundedIntegral <*> arbitraryBoundedIntegral <*> arbitraryBoundedIntegral))
      let base = 0x812345
          (port, answered) = P.last (sampleN 12000 (withClockResetEnable @System clockGen resetGen enableGen simulation))
          simulation :: HiddenClockResetEnable System => Signal System (Port, (Bool, Int))
          simulation = bundle (head ports, bundle ((&&) <$> written mem <*> (P.null <$> list), wrong))
           where
            list = register writes ((\ok l -> if ok then P.drop 1 l else l) <$> writeAccepted mem <*> list)
            offered = (\case { (b : _) -> Just b; _ -> Nothing }) <$> list
            -- "written" may never be shown while the memory still has something to do.
            wrong = register 0 ((\w p n -> if w && not (P.null (answers p) && P.null (places p) && P.null (parts p)) then n + 1 else n) <$> written mem <*> head ports <*> wrong)
            (mem, outs', _) = memoryPorts (pure base) (Requests (pure Nothing) (pure False) offered) (map (fmap portOutput) ports)
            ports = memory4 30 True outs'
          expected = [ (toInteger base * 4096 + toInteger p * 64 + 16 * i, P.fromInteger (toInteger v `div` 2 P.^ (128 * i)), P.fromInteger (toInteger mask `div` 2 P.^ (16 * i)))
                     | Write p mask v <- writes, i <- [0 .. 3] ]
      answered `shouldBe` (True, 0)
      (stored port == expected) `shouldBe` True

  describe "registers" $ do
    it "start the model once, report its end and return the candidates" $ do
      let list from = P.foldr (\i v -> Just (Candidate (P.fromIntegral (from + 7 * i)) (P.fromIntegral (500 - 100 * i))) +>> v) (repeat Nothing) [0 .. 18 :: Int]
          script = P.zipWith Writing [0x40, 0x44 ..] [151644, 5, 6, 151935] P.++
                   [ Writing 0x14 4097, Writing 0x18 0x21C01, Writing 0x1C 0x812345, Reading 0x40, Reading 0x14, Reading 0x18, Reading 0x1C
                   , Reading 0x0C, Writing 0x08 1, Reading 0x0C, Writing 0x08 1, Pause 300, Reading 0x0C, Reading 0x20, Reading 0x24
                   , Writing 0x0C 2, Reading 0x0C, Reading 0x00, Reading 0x04, Reading 0x3C, Reading 0x44, Reading 0x4C ]
                   P.++ P.map Reading (P.concat [[from, from + 4 .. from + 0x9C] | from <- [0x100, 0x200 .. 0x400]])
          (values, starts, images) = busResults (map (list . (1000 *)) (1 :> 2 :> 3 :> 4 :> Nil)) script
          candidateWords from = P.concat [[0x80000000 + 1000 * from + 7 * i, P.fromInteger ((500 - 100 * toInteger i) `mod` 2 P.^ (32 :: Int))] | i <- [0 .. 18]] P.++ [0, 0]
      starts `shouldBe` [Start (151644 :> 5 :> 6 :> 151935 :> Nil) 2 4097 True 28]
      L.nub images `shouldBe` [0, 0x812345]
      P.take 10 values `shouldBe` [151644, 4097, 0x21C01, 0x812345, 0, 1, 2, P.last (P.take 8 values), 50, 0]
      (values P.!! 7) `shouldSatisfy` (\c -> c >= 200 && c <= 203)
      P.drop 10 values `shouldBe` [0x4F4C4C4D, 3, 0, 5, 151935] P.++ P.concatMap candidateWords [1 .. 4]

    it "let the chip write on its own until a stop token" $ do
      let (values, starts) = loopResults (writing 100 28 0x1C02 [Writing 0x50 (0x80000000 + 17)] P.++ answerReads 6 P.++ [Reading 0x50])
      P.map (\s -> (head (inputs s), position s)) starts `shouldBe` [(5, 100), (8, 101), (11, 102), (14, 103)]
      values `shouldBe` [4, 8, 11, 14, 17, 0, 0, 0, 0x12, 0x80000011]

    it "let the chip write on its own until the limit, or the end of the context" $ do
      let (values, starts) = loopResults (writing 100 3 0x1C02 [] P.++ answerReads 3)
      P.map (head . inputs) starts `shouldBe` [5, 8, 11]
      P.take 4 values `shouldBe` [3, 8, 11, 14]
      let (values', starts') = loopResults (writing 8190 100 0x1C02 [] P.++ answerReads 2)
      P.map position starts' `shouldBe` [8190, 8191]
      P.take 3 values' `shouldBe` [2, 8, 11]

    it "let the chip continue after a pass of several tokens, and halt when told to" $ do
      let (values, starts) = loopResults (writing 40 0 0x21C02 [] P.++ answerReads 1)
      starts `shouldBe` [Start (5 :> 6 :> 7 :> 0 :> Nil) 2 40 True 28]
      P.take 1 values `shouldBe` [0]  -- the limit 0 ends the writing before the first choice
      let (values', starts') = loopResults (writing 40 1000 0x21C02 [] P.++ [Pause 300, Writing 0x08 2, Pause 500, Reading 0x34, Reading 0x0C])
      P.map position starts' `shouldBe` P.take (P.length starts') (40 : [43 ..])
      P.map (head . inputs) (P.drop 1 starts') `shouldBe` P.take (P.length starts' - 1) [10, 13 ..]
      P.length starts' `shouldSatisfy` (\n -> n > 3 && n < 20)
      values' `shouldBe` [P.fromIntegral (P.length starts'), 0x12]

    it "let the chip wait while the answer is full" $ do
      let (values, starts) = loopResults (writing 0 600 0x1C02 [Writing 0x30 7] P.++ [Pause 25000, Reading 0x34, Writing 0x38 100, Pause 5000, Reading 0x34, Reading 0x800])
      P.length starts `shouldBe` 600
      values `shouldBe` [512, 600, 8 + 3 * 512]

  describe "memory test" $ do
    let place name = testAddress name ++# 0 :: BitVector 12
        run operation from n = [ Writing (place TestOperation) (P.fromIntegral (P.fromEnum operation)), Writing (place TestImage) 0x812345
                               , Writing (place TestFirst) from, Writing (place TestCount) n, Writing (place TestSeed) 0x9E3779B9
                               , Writing (place TestControl) 1, Interrupt ]
        counts = P.map (Reading . place) [TestStatus, TestBeats, TestWrong, TestSum]
        words' b = unpack b :: Vec 16 (BitVector 32)
        sumOf = P.sum . P.concatMap (toList . words')

    it "fills memory with the pattern" $ do
      let (values, writes) = testResults (run Fill 70 50 P.++ counts)
          expected = [ (0x812345 * 4096 + a * 64 + 16 * i, P.fromInteger (toInteger (patternAt 0x9E3779B9 (P.fromInteger a)) `div` 2 P.^ (128 * i)), maxBound)
                     | a <- [70 .. 119], i <- [0 .. 3] ]
      values `shouldBe` [2, 0, 0, 0]
      (writes == expected) `shouldBe` True

    it "counts, compares and adds up what it reads, several times in a row" $ do
      let (values, _) = testResults (run ReadRange 70 300 P.++ counts P.++ run ReadRange 5 1 P.++ counts P.++ run ReadCache 9 37 P.++ counts)
          cacheBeats = P.concat [ [a | p <- [0, 32], a <- (scales + 9 * 256 + p `div` 32) : [vectors + 9 * 16384 + 2 * p .. vectors + 9 * 16384 + 2 * P.min 37 (p + 31) + 1]]
                                | (scales, vectors) <- [(keyScalesAt, keysAt), (valueScalesAt, valuesAt)] ]
          beatsAt = P.map (beatAt 0x812345 . toInteger)
      values `shouldBe` [2, 300, 300, sumOf (beatsAt [70 .. 369]), 2, 1, 1, sumOf (beatsAt [5 :: Int])
                        , 2, 156, 0, sumOf (beatsAt cacheBeats)]

data Action = Writing (BitVector 12) (BitVector 32) | Reading (BitVector 12) | Pause Int | Interrupt
  deriving (Generic, NFDataX, Show)

-- | Runs the script on the bus with a model that is busy for 200 cycles and takes 50 beats. The values read, the
-- starts and the image addresses seen.
busResults :: Candidates -> [Action] -> ([BitVector 32], [Start], [Page])
busResults list script = ([v | (Just v, _, _) <- rows], [s | (_, Just s, _) <- rows], [i | (_, _, i) <- rows])
 where
  rows = sampleN 8000 (withClockResetEnable @System clockGen resetGen enableGen simulation)
  simulation :: HiddenClockResetEnable System => Signal System (Maybe (BitVector 32), Maybe Start, Page)
  simulation = bundle (got, start, image)
   where
    (out, start, image, _) = registers bus ((/= 0) <$> left) ((> 150) <$> left) (pure (PortErrors False False)) (pure list)
    left = register (0 :: Int) ((\s n -> if isJust s then 200 else P.max 0 (n - 1)) <$> start <*> left)
    (bus, got) = processor script (pure False) out

-- | Starts writing: tokens 5, 6 and 7 from a position, then the limit, the options and more writes, then waits for the
-- end. The stand-in model offers the last token plus 3, after 30 cycles.
writing :: BitVector 32 -> BitVector 32 -> BitVector 32 -> [Action] -> [Action]
writing from limit options more =
  [Writing 0x40 5, Writing 0x44 6, Writing 0x48 7, Writing 0x14 from, Writing 0x28 limit, Writing 0x18 options, Writing 0x2C 0]
  P.++ more P.++ [Writing 0x08 1]

-- | Waits for the end, then reads the number of tokens written, the first n tokens, the beats and the status.
answerReads :: Int -> [Action]
answerReads n = [Pause 3000, Reading 0x34] P.++ P.map (Reading . (0x800 +) . (4 *) . P.fromIntegral) [0 .. n - 1] P.++ [Reading 0x24, Reading 0x0C]

loopResults :: [Action] -> ([BitVector 32], [Start])
loopResults script = ([v | (Just v, _) <- rows], [s | (_, Just s) <- rows])
 where
  rows = sampleN 40000 (withClockResetEnable @System clockGen resetGen enableGen simulation)
  simulation :: HiddenClockResetEnable System => Signal System (Maybe (BitVector 32), Maybe Start)
  simulation = bundle (got, start)
   where
    (out, start, _, interrupt) = registers bus ((/= 0) <$> left) (pure False) (pure (PortErrors False False)) best
    left = register (0 :: Int) ((\s n -> if isJust s then 30 else P.max 0 (n - 1)) <$> start <*> left)
    best = register (repeat (repeat Nothing)) ((\s b -> case s of
      Just Start{inputs, extra} -> repeat (Just (Candidate (inputs !! extra + 3) 0) :> repeat Nothing)
      Nothing -> b) <$> start <*> best)
    (bus, got) = processor script interrupt out

-- | Performs the actions on the register bus: its signals, and the values read.
processor :: HiddenClockResetEnable dom => [Action] -> Signal dom Bool -> Signal dom LiteOut -> (Signal dom LiteIn, Signal dom (Maybe (BitVector 32)))
processor script interrupt out = (bus, got)
 where
  -- Address and data are offered until accepted; the address of a write comes one cycle after its data.
  state = register (script, 0 :: Int, False) (nextState <$> interrupt <*> out <*> state)
  nextState over LiteOut{..} (s, n, asked) = case s of
    [] -> ([], 0, False)
    Pause k : rest | n == k -> (rest, 0, False)
                   | otherwise -> (s, n + 1, False)
    Interrupt : rest -> if over then (rest, 0, False) else (s, 0, False)
    Writing _ _ : rest | liteBvalid -> (rest, 0, False)
                   | otherwise -> (s, n + 1, asked || (liteAwready && liteWready))
    Reading _ : rest | liteRvalid && n > 12 -> (rest, 0, False)  -- the answer has to wait for a while
                 | otherwise -> (s, n + 1, asked || liteArready)
  bus = (\o (s, n, asked) -> let idle = LiteIn 0 False 0 15 False True 0 False False in case s of
    Writing a v : _ | not asked && not (liteBvalid o) -> idle { liteAwaddr = a, liteAwvalid = n > 0, liteWdata = v, liteWvalid = True }
    Reading a : _ -> idle { liteAraddr = if asked then 0 else a, liteArvalid = not asked, liteRready = n > 12 }
    _ -> idle) <$> out <*> state
  got = (\o b -> if liteRvalid o && liteRready b then Just (liteRdata o) else Nothing) <$> out <*> bus

-- | Runs the memory test with a memory that pauses at random. The values read, and what port 0 has written.
testResults :: [Action] -> ([BitVector 32], [(Integer, BitVector 128, BitVector 16)])
testResults script = (catMaybes (P.map P.fst rows), stored (P.snd (P.last rows)))
 where
  wanted = P.length [() | Reading _ <- script]
  rows = untilAll wanted (P.take 40000 (sample (withClockResetEnable @System clockGen resetGen enableGen simulation)))
  untilAll 0 _ = []
  untilAll n (x : xs) = x : untilAll (if isJust (P.fst x) then n - 1 else n) xs
  untilAll _ [] = error "the test never ended"
  simulation :: HiddenClockResetEnable System => Signal System (Maybe (BitVector 32), Port)
  simulation = bundle (got, head ports)
   where
    (out, masters, finished) = memoryTest bus (map (fmap portOutput) ports)
    ports = memory4 40 True masters
    (bus, got) = processor script finished out
