-- | The complete model for one pass of up to four positions: runs the program of "OpenLLM.Transformer.Program" on one
-- shared engine, two attention units, one vector unit and one INT8 converter.
--
-- > memory -> engine -> collector -> wide memory -> vector unit -> hidden state, wide memory
-- >    \--> constants ------------------------------^          \-> INT8 converter -> engine vectors, K and V in DRAM
--
-- The engine multiplies each weight by the activations of all positions at once. The vector unit and the INT8 converter
-- serve one position after the other.
--
-- Results of a matrix come out of the engine one row at a time and are collected in groups of 4. Then:
--
-- * Q, K, V and gate go to the wide memory.
-- * Up is multiplied by SiLU(gate) at once, and replaces gate in the wide memory.
-- * Output and down are added to the hidden state at once.
-- * The output projection, which uses the embedding matrix again, goes to the lists of candidates.
module OpenLLM.Transformer.Transformer
  ( Lane, Start(..), Candidates, Write(..), Memory(..), Requests(..), transformer, transformerTop
  ) where

import Clash.Prelude
import Data.Maybe (isJust, fromMaybe)
import OpenLLM.Arithmetic (flagDelay, delayLine, roundingShifter, saturated)
import OpenLLM.AttentionHead (HeadBeat(..), attentionHead)
import OpenLLM.Candidates
import OpenLLM.Engine.Engine (Beat, Mode(KeyQuery), Row(Row), engine)
import qualified OpenLLM.Engine.Engine as Engine
import OpenLLM.Engine.Rescaler (rescaler)
import OpenLLM.Transformer.Layout
import OpenLLM.Transformer.Program
import OpenLLM.Transformer.Reader
import OpenLLM.Quantiser (Scale(..), quantiser)
import OpenLLM.Scores (KeyScale(KeyScale))
import qualified OpenLLM.VectorUnit as V

-- | A position within the pass.
type Lane = Unsigned 2

-- | Which of the two attention units. Unit 0 serves lanes 0 and 2, unit 1 lanes 1 and 3.
type Unit = Unsigned 1

data Start = Start
  { inputs   :: Vec 4 Token
  , extra    :: Lane        -- ^ number of positions after the first one
  , position :: Unsigned 13 -- ^ of the first token; the others follow
  , wanted   :: Bool        -- ^ compute the candidates for the next token after each position
  , layers   :: Unsigned 5  -- ^ 28, or less for tests
  } deriving (Generic, NFDataX, Show, Eq)

-- | Place in the hidden state, in groups of 4 elements.
type HiddenPlace = Unsigned 9

-- | Place in the wide memory of one lane, in groups of 4 elements.
type WidePlace = Unsigned 11

-- | After each lane.
type Candidates = Vec 4 (Vec 20 (Maybe Candidate))

type Values = Vec 4 (Signed 32)

data Write = Write
  { place :: Address
  , bytes :: BitVector 64  -- ^ which bytes to write, lowest bit first
  , beat  :: Beat
  } deriving (Generic, NFDataX, Show, Eq)

-- | What the memory tells the model.
data Memory dom = Memory
  { burstAccepted :: Signal dom Bool
  , incoming      :: Signal dom (Maybe Beat)  -- ^ stays until it is taken
  , writeAccepted :: Signal dom Bool
  , written       :: Signal dom Bool          -- ^ all accepted writes are visible to reads
  }

data Requests dom = Requests
  { burst        :: Signal dom (Maybe Burst)  -- ^ stays until it is accepted
  , taken        :: Signal dom Bool           -- ^ the incoming beat is used in this cycle
  , writeRequest :: Signal dom (Maybe Write)  -- ^ stays until it is accepted
  }

data Stage = Idle | Preparing (Index 5) | Running
  deriving (Generic, NFDataX, Show, Eq)

transformer
  :: forall dom. HiddenClockResetEnable dom
  => Shape
  -> Signal dom (Maybe Start)                      -- ^ ignored while busy
  -> Memory dom
  -> ( Signal dom Bool                             -- ^ busy
     , Signal dom Candidates                       -- ^ once no longer busy; only for the lanes of the pass
     , Requests dom )
transformer shape start memory = (busy, best, Requests{burst = bursts, taken = taken', writeRequest = writes})
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  number :: Num a => Int -> a
  number = fromIntegral

  -- ---------------------------------------------------------------------------------------------------------
  -- Sequencer

  stage :: Signal dom Stage
  stage = register Idle (nextStage <$> stage <*> start <*> instruction <*> request <*> done)
  nextStage Idle s _ _ _ = if isJust s then Preparing 0 else Idle
  nextStage (Preparing i) _ ins r _
    | i /= maxBound = Preparing (i + 1)
    | otherwise = case ins of
        ProgramEnd      -> Idle
        OptionalEnd     -> if wanted r then Preparing 0 else Idle
        _ | loops ins   -> Preparing 0
          | otherwise   -> Running
  nextStage Running _ _ _ d = if d then Preparing 0 else Running

  busy = (/= Idle) <$> stage
  running = (== Running) <$> stage
  decided = (== Preparing maxBound) <$> stage
  instructionStart = register False ((\d i -> d && not (loops i || i == ProgramEnd || i == OptionalEnd)) <$> decided <*> instruction)
  loops = \case { EachPosition _ -> True; EachRound _ -> True; EachQueryHead _ -> True; EachKVHead _ -> True; EachLayer _ -> True; _ -> False }

  request = pipe (Start (repeat 0) 0 0 False 1) ((\st s old -> case (st, s) of { (Idle, Just new) -> new; _ -> old }) <$> stage <*> start <*> request)

  -- Instruction, lane, head, layer.
  counters :: Signal dom (Unsigned 6, Lane, Unsigned 4, Unsigned 5)
  counters = register (0, 0, 0, 0) (nextCounters <$> stage <*> decided <*> ((&&) <$> running <*> done) <*> instruction <*> request <*> counters)
  nextCounters Idle _ _ _ _ _ = (0, 0, 0, 0)
  nextCounters _ ok d ins r (pc, q, h, l) = case ins of
    EachPosition back  | ok -> if q == extra r then (pc + 1, 0, h, l) else (back, q + 1, h, l)
    EachRound back     | ok -> if q == 0 && extra r >= 2 then (back, 2, h, l) else (pc + 1, 0, h, l)
    EachQueryHead back | ok -> loopCounters back (2 * kvHeads shape)
    EachKVHead back    | ok -> loopCounters back (kvHeads shape)
    EachLayer back | ok     -> if l == layers r - 1 then (pc + 1, 0, 0, l) else (back, 0, 0, l + 1)
    OptionalEnd | ok        -> (pc + 1, q, h, l)
    _ | d                   -> (pc + 1, q, h, l)
      | otherwise -> (pc, q, h, l)
   where
    loopCounters back n = if h == number (n - 1) then (pc + 1, 0, 0, l) else (back, 0, h + 1, l)
  headNumber = (\(_, _, h, _) -> h) <$> counters
  layerNumber = (\(_, _, _, l) -> l) <$> counters
  -- The lane of an instruction for one position, or the first of the two lanes in attention.
  lane = pipe 0 ((\(_, q, _, _) -> q) <$> counters)
  lastLane = pipe 0 (extra <$> request)
  lanes = 0 :> 1 :> 2 :> 3 :> Nil :: Vec 4 Lane

  instruction :: Signal dom Instruction
  instruction = pipe ProgramEnd (asyncRom program . (\(pc, _, _, _) -> pc) <$> counters)

  instructionFlag f = pipe False (f <$> instruction) :: Signal dom Bool
  multiplying = instructionFlag (\case { MatrixProduct _ -> True; _ -> False })
  attending = instructionFlag (== HeadAttention)
  loading = instructionFlag (\case { Load _ -> True; _ -> False })

  -- What the elements go through. Also set for the matrices whose results go straight to the vector unit.
  route :: Signal dom (Step, Source, Target, Span)
  route = pipe (Transfer, FromHidden, Nowhere, WholeModel) (routeOf <$> instruction)
   where
    routeOf (Elementwise s a b c)  = (s, a, b, c)
    routeOf (MatrixProduct Up)     = (Transfer, FromWide, ToWide, WholeModel)
    routeOf (MatrixProduct Output) = (Transfer, FromHidden, ToHidden, WholeModel)
    routeOf (MatrixProduct Down)   = (Transfer, FromHidden, ToHidden, WholeModel)
    routeOf _                      = (Transfer, FromHidden, Nowhere, WholeModel)
  stepOf = (\(s, _, _, _) -> s) <$> route
  source = (\(_, s, _, _) -> s) <$> route
  target = (\(_, _, t, _) -> t) <$> route
  stretch = (\(_, _, _, s) -> s) <$> route
  oneHead = (== OneHead) <$> stretch
  -- Q, K, V and gate.
  collecting = instructionFlag (\case { MatrixProduct Query -> True; MatrixProduct Key -> True; MatrixProduct Value -> True; MatrixProduct Gate -> True; _ -> False })
  gating = instructionFlag (== MatrixProduct Up)

  -- First group of the current head in the wide memory.
  base = pipe 0 ((\one h -> if one then unpack (0 ++# pack h ++# (0 :: BitVector 5)) else 0) <$> oneHead <*> headNumber) :: Signal dom WidePlace

  finished = pipe False  -- one cycle for the last write to reach its memory
  done = finished (foldr1 (\a b -> (||) <$> a <*> b)
    (loaded :> measured :> vectorWritten :> stored :> collectedAll :> flushed :> attended :> embedded :> scored :> Nil))

  -- ---------------------------------------------------------------------------------------------------------
  -- Reading from DRAM

  layerAt :: Signal dom Address
  layerAt = delayLine d3 0 ((\l -> number layersAt + resize (mul l (number (layerStride shape) :: Unsigned 20))) <$> layerNumber)

  -- KV head, counted over all layers.
  block :: Signal dom (Unsigned 8)
  block = pipe 0 ((\l g -> truncateB (mul l (number (kvHeads shape) :: Unsigned 4)) + resize g) <$> layerNumber <*> headNumber)

  range :: Signal dom (Address, Unsigned 22)
  range = delayLine d2 (0, 1) (region <$> instruction <*> lastLane)
  region ins after = case ins of
    Load AttentionNormConstants -> picker AttentionNorm (normBeats shape)
    Load FeedNormConstants      -> picker FeedNorm (normBeats shape)
    Load HeadNormConstants      -> picker HeadNorms 17
    Load RotaryConstants        -> (0, 4 * (fromIntegral after + 1))
    Load HeaderConstants        -> (number headerAt, 1)
    Load FinalNormConstants     -> (number finalNormAt, number (normBeats shape))
    EmbeddingLookup             -> (0, number (rowBeats Embedding))
    MatrixProduct Embedding     -> (number embeddingAt, number (matrixBeats shape Embedding))
    MatrixProduct m             -> matrix m
    _                           -> (0, 1)

  picker :: Part -> Int -> (Address, Unsigned 22)
  picker part n = (number (offset shape part), number n)

  -- Spelled out, so that all numbers are constants in the hardware.
  matrix m = case m of
    Query -> whole Query; Key -> whole Key; Value -> whole Value; Output -> whole Output
    Gate -> whole Gate; Down -> whole Down; Up -> whole Up; Embedding -> whole Embedding
  whole m = picker (Weights m) (matrixBeats shape m)

  rowBeats m = scaleBeats shape m + dataBeats shape m
  embeddingRow = delayLine d3 0 ((\r q -> number embeddingAt + resize (mul (inputs r !! q) (number (rowBeats Embedding) :: Unsigned 5))) <$> request <*> lane) :: Signal dom Address

  start' = pipe 0 ((\ins l (o, _) r e -> case ins of
    Load RotaryConstants -> number rotaryAt + resize (position r) `shiftL` 2
    Load HeaderConstants -> o
    Load FinalNormConstants -> o
    MatrixProduct Embedding -> o
    EmbeddingLookup -> e
    _ -> l + o) <$> instruction <*> layerAt <*> range <*> request <*> embeddingRow) :: Signal dom Address
  job = (\enable ins a (_, n) b p -> if not enable then Nothing else case ins of
    HeadAttention   -> Just (Cache b p)
    Load _          -> Just (Range a n)
    EmbeddingLookup -> Just (Range a n)
    MatrixProduct _ -> Just (Range a n)
    _               -> Nothing) <$> instructionStart <*> instruction <*> start' <*> range <*> block <*> newestRead
  bursts = reader job (burstAccepted memory)

  arriving = mux running (incoming memory) (pure Nothing)
  taken' = (\b l lr m a ar e er -> isJust b && ((l && lr) || m || (a && ar) || (e && er)))
           <$> arriving <*> loading <*> loadReady <*> multiplying <*> attending <*> cacheReady <*> embedding <*> embeddingReady

  -- ---------------------------------------------------------------------------------------------------------
  -- Constants: weights of the norms, cos and sin, exponents of the matrices

  isRotary = instructionFlag (== Load RotaryConstants)
  isHeads = instructionFlag (== Load HeadNormConstants)

  -- A beat is 4 groups of 32-bit values, or 8 groups of 16-bit values.
  loadCount :: Signal dom (Unsigned 8, Unsigned 3)
  loadCount = register (0, 0) (nextLoad <$> running <*> loading <*> arriving <*> isRotary <*> loadCount)
  nextLoad False _ _ _ _ = (0, 0)
  nextLoad _ True (Just _) rotary (n, i) = if i == (if rotary then 7 else 3) then (n + 1, 0) else (n, i + 1)
  nextLoad _ _ _ _ now = now
  loadReady = (\rotary (_, i) -> i == (if rotary then 7 else 3)) <$> isRotary <*> loadCount

  isHeader = instructionFlag (== Load HeaderConstants)
  isExponents = (\h e (n, _) -> e || (h && n == 16)) <$> isHeads <*> isHeader <*> loadCount
  loaded = (\t l (_, n) (i, _) -> t && l && i == resize (n - 1)) <$> taken' <*> loading <*> range <*> loadCount

  constantWrite = pipe Nothing (constantEntry <$> arriving <*> loading <*> isExponents <*> isRotary <*> isHeads <*> loadCount)
  constantEntry (Just b) True False rotary heads (n, i)
    | rotary    = Just (rotaryPlace + (resize n `shiftL` 3) + resize i, map (resize . halfword) (unpackLow (halves !! i) :: Vec 4 (BitVector 16)))
    | otherwise = Just ((if heads then headNormsPlace else 0) + (resize n `shiftL` 2) + resize i
                       , map unpack (unpackLow (quarters !! (truncateB i :: Unsigned 2)) :: Vec 4 (BitVector 32)))
   where
    halves = unpackLow b :: Vec 8 (BitVector 64)
    quarters = unpackLow b :: Vec 4 (BitVector 128)
    halfword v = unpack v :: Signed 16
  constantEntry _ _ _ _ _ _ = Nothing

  exponents :: Signal dom (Vec 8 (Signed 8))
  exponents = pipe (repeat 0) ((\e h t b old -> case b of
      Just v | e && t -> let new = map unpack (takeI (unpackLow v :: Vec 64 (BitVector 8)))
                         in if h then replace Embedding (head new) old else replace Embedding (old !! Embedding) new
      _ -> old) <$> isExponents <*> isHeader <*> taken' <*> arriving <*> exponents)

  constant = memoryOf d1024 constantPlace constantWrite
  constantPlace = (\s b i -> case s of { Normalisation w -> w + i; Rotation -> rotaryPlace + i; _ -> b }) <$> stepOf <*> pure 0 <*> constantIndex
  -- Every lane has its own cos and sin.
  constantIndex = (\s q i -> case s of { Rotation -> (fromIntegral q `shiftL` 5) + truncateB i; _ -> truncateB i }) <$> stepOf <*> lane <*> issuePlace

  -- ---------------------------------------------------------------------------------------------------------
  -- Embedding: one beat of group scales, then 32 groups of 4 weights per beat

  embedding = instructionFlag (== EmbeddingLookup)
  embeddingPlace :: Signal dom (Bool, WidePlace)
  embeddingPlace = register (False, 0) ((\active e b (ready', n) -> if not active then (False, 0) else if not (e && isJust b) then (ready', n) else if ready' then (True, n + 1) else (True, 0))
                                        <$> running <*> embedding <*> arriving <*> embeddingPlace)
  embeddingReady = (\(ok, n) -> not ok || (truncateB n :: Unsigned 5) == maxBound) <$> embeddingPlace
  embeddingGroup = (\active e b (ok, n) -> if active && e && ok && isJust b then Just (truncateB n) else Nothing)
                   <$> running <*> embedding <*> arriving <*> embeddingPlace :: Signal dom (Maybe HiddenPlace)
  -- A scale serves 8 groups of 4.
  embeddingScales :: Signal dom Beat
  embeddingScales = pipe 0 ((\b g (ok, n) old -> case b of
      Just v | not ok -> v
      _ | isJust g && (truncateB n :: Unsigned 3) == maxBound -> old `shiftR` 8
        | otherwise -> old) <$> arriving <*> embeddingGroup <*> embeddingPlace <*> embeddingScales)
  fourWeights = pipe (repeat 0) ((\b (_, n) -> map unpack (unpackLow ((unpackLow (fromMaybe 0 b) :: Vec 32 (BitVector 16)) !! (truncateB n :: Unsigned 5))))
                                 <$> arriving <*> embeddingPlace) :: Signal dom (Vec 4 (Signed 4))
  fourScale = pipe 0 ((\s -> bitCoerce (0 :: Bit, slice d7 d0 s)) <$> embeddingScales) :: Signal dom (Signed 9)
  embeddingShift = pipe 0 ((\es -> fromIntegral (negate (es !! Embedding))) <$> exponents) :: Signal dom (Unsigned 6)
  embeddingValues = bundle (map (\w -> roundingShifter ((\p -> resize p `shiftL` 16) <$> pipe 0 (mul <$> w <*> fourScale :: Signal dom (Signed 13)) :: Signal dom (Signed 31)) embeddingShift)
                                (unbundle fourWeights)) :: Signal dom Values
  embeddingWrite = (\q g v -> (\i -> ((q, i), v)) <$> g) <$> lane <*> foldl (\s _ -> register Nothing s) embeddingGroup (replicate d5 ()) <*> embeddingValues
  embedded = (\w -> fmap (snd . fst) w == Just (number (modelSize shape `div` 4 - 1))) <$> embeddingWrite

  -- ---------------------------------------------------------------------------------------------------------
  -- Engine, its INT8 vectors and the attention units

  -- Every lane has a memory. Words 0 to 47 hold its activations. Words 48 to 63 hold Q of lanes 0 and 1, in the memories
  -- that the two pairs of the engine use for it, and words 112 to 127 Q of lanes 2 and 3: two words for each pair of query
  -- heads, with 64 elements of each head in a word. The lower and the upper half of a word are separate memories.
  vectorWrite = pipe Nothing (bankWrite <$> target <*> lane <*> headNumber <*> packed)
  bankWrite t q h (Just (n, v)) = case t of
    ToActivations -> Just (q, testBit n 0, fromIntegral (n `shiftR` 1), v)
    ToQuery       -> Just (2 * fromIntegral (unitOf q), testBit h 0, queryPlace (roundOf q) (truncateB (h `shiftR` 1)) + resize n, v)
    _             -> Nothing
  bankWrite _ _ _ Nothing = Nothing
  queryPlace :: Bit -> Unsigned 3 -> Unsigned 7
  queryPlace r g = unpack (pack r ++# (3 :: BitVector 2) ++# pack g ++# (0 :: BitVector 1))
  -- Starts with zeros, because an unused lane shares multipliers with its neighbour, and undefined values would spread
  -- in simulation.
  bank i upper = blockRam (replicate d128 0) vectorPlace
    (( \case
      Just (q, u, n, v) | q == i && u == upper -> Just (n, v)
      _ -> Nothing) <$> vectorWrite) :: Signal dom Beat
  vectorPlace = (\a q g n -> if a then queryPlace (roundOf q) (truncateB g) + resize n else resize n) <$> attending <*> lane <*> headNumber <*> engineCount :: Signal dom (Unsigned 7)
  vector i = (\a b -> map unpack (unpackLow a) ++ map unpack (unpackLow b)) <$> bank i False <*> bank i True :: Signal dom (Vec 128 (Signed 8))

  unitOf :: Lane -> Unit
  unitOf q = unpack (pack (lsb q))
  roundOf :: Lane -> Bit
  roundOf = msb

  shapeOfRow = pipe (Row KeyQuery 0 2) (rowOf <$> instruction)
  rowOf (MatrixProduct m) = Row Engine.Weights (number (scaleBeats shape wide)) (number (dataBeats shape wide))
   where wide = if m == Down then Down else Query
  rowOf _ = Row KeyQuery 0 2

  engineBeats = (\m k b -> if m || k then b else Nothing) <$> multiplying <*> scoring <*> arriving
  (engineCount, sums) = engine shapeOfRow engineBeats (unconcat d2 (map vector lanes))
  laneSums = concat sums :: Vec 4 (Signal dom (Maybe (Signed 32)))

  -- K and V are read up to the newest lane of the round. Scales travel ahead of 32 positions, and move down by one
  -- after each position.
  newestRead :: Signal dom (Unsigned 13)
  newestRead = pipe 0 ((\r q after -> position r + fromIntegral (if q == after then q else q + 1)) <$> request <*> lane <*> lastLane)
  slots :: Signal dom (Unsigned 7, Unsigned 13)
  slots = register (0, 0) (nextSlot <$> attending <*> taken' <*> newestRead <*> slots)
  nextSlot a t newest' (s, p)
    | not (a && t)                   = (s, p)
    | s == 0                         = (1, p)
    | testBit s 0                    = (s + 1, p)
    | p == newest'                   = (0, 0)
    | s == 64                        = (0, p + 1)
    | otherwise                      = (s + 1, p + 1)
  isScales = (== 0) . fst <$> slots
  headScales :: Signal dom Beat
  headScales = pipe 0 ((\a t s (n, _) b old -> case b of
      Just v | a && t && s -> v
      _ | a && t && not (testBit n 0) -> old `shiftR` 16
        | otherwise -> old) <$> attending <*> taken' <*> isScales <*> slots <*> arriving <*> headScales)

  -- Both units take a beat at the same time, unless it is too new for the first one.
  cacheReady = (||) <$> isScales <*> unitsReady
  unitsReady = foldr1 (\a b -> (&&) <$> a <*> b) (zipWith (\w u -> (\w' r -> not w' || r) <$> w <*> unitReady u) concerned units)
  scoring = foldr1 (\a b -> (||) <$> a <*> b) (map (fmap isJust . unitKeys) units)
  unitReady (r, _, _) = r
  unitKeys (_, k, _) = k

  serving = map (\u -> pipe False ((\q after -> q + fromIntegral u <= after) <$> lane <*> lastLane)) unitNumbers
  newestOf = map (\u -> pipe 0 ((\r q -> position r + fromIntegral (q + fromIntegral u)) <$> request <*> lane)) unitNumbers :: Vec 2 (Signal dom (Unsigned 13))
  concerned = zipWith (\s l -> (\s' l' (_, p) -> s' && p <= l') <$> s <*> l <*> slots) serving newestOf
  unitNumbers = 0 :> 1 :> Nil :: Vec 2 Unit

  units = zipWith4 (\u w l pair -> attentionHead (queryPair u) (headBeats w l) pair) unitNumbers concerned newestOf sums
  headBeats wanting newest' = (\a s ok w' l (_, p) w b -> case b of
      Just v | a && not s && ok && w' -> Just (HeadBeat (KeyScale (unpack (slice d10 d0 w)) (resize (unpack (slice d15 d11 w) :: Signed 5)) (p == 0) (p == l)) v)
      _ -> Nothing) <$> attending <*> isScales <*> unitsReady <*> wanting <*> newest' <*> slots <*> headScales <*> arriving

  -- For both query heads that a unit works on.
  queryPair :: Unit -> Signal dom (Vec 2 (Unsigned 16, Signed 6))
  queryPair u = pipe (repeat (0, 0)) (bundle (map scaleOf (0 :> 1 :> Nil)))
   where
    scaleOf :: Bit -> Signal dom (Unsigned 16, Signed 6)
    scaleOf half = asyncRam d16 (scalePlace <$> lane <*> headNumber) (scaleWrite half <$> converted <*> target <*> lane <*> headNumber)
    scaleWrite half (Just (Scale m e)) ToQuery q h | unitOf q == u && lsb h == half = Just (scalePlace q (h `shiftR` 1), (m, e))
    scaleWrite _ _ _ _ _ = Nothing
    scalePlace q g = unpack (pack (roundOf q) ++# (truncateB (pack g) :: BitVector 3)) :: Unsigned 4

  -- Each unit delivers four results of both heads every 4 cycles. They wait in a register until their turn, which comes
  -- once for each unit and head in 4 cycles.
  turn = register 0 (turn + 1) :: Signal dom (Unsigned 2)
  attentionWrites = zipWith waiting unitNumbers units
  attentionWrite = foldr1 (\a b -> (<|>) <$> a <*> b) (map fst attentionWrites)
  attended = (&&) <$> attending <*> foldr1 (\a b -> (&&) <$> a <*> b) (zipWith (\s (_, d) -> (\s' d' -> not s' || d') <$> s <*> d) serving attentionWrites)
  waiting u (_, _, sums') = (write, ended)
   where
    four' = pipe (repeat (repeat 0)) ((\r old -> maybe old (\(_, v) -> old <<+ v) r) <$> sums' <*> four') :: Signal dom (Vec 4 (Vec 2 (Signed 32)))
    full = register Nothing ((\case
      Just (i, _) | (fromIntegral i :: Unsigned 7) .&. 3 == 3 -> Just (truncateB ((fromIntegral i :: Unsigned 7) `shiftR` 2))
      _ -> Nothing) <$> sums') :: Signal dom (Maybe (Unsigned 5))
    held = pipe (0, repeat (repeat 0)) ((\f v old -> maybe old (, v) f) <$> full <*> four' <*> held)
    left = register 0 ((\f n -> if isJust f then 4 else if n == 0 then 0 else n - 1) <$> full <*> left) :: Signal dom (Unsigned 3)
    write = (\n t (i, vs) q g -> if n /= 0 && unpack (slice d1 d1 t) == u
                                then Just ((q + fromIntegral u, placeOf g (lsb t) i), map (!! lsb t) vs) else Nothing)
            <$> left <*> turn <*> held <*> lane <*> headNumber
    ended = register False ((\r n (i, _) old -> r && (old || (n == 1 && i == maxBound))) <$> running <*> left <*> held <*> ended)
  placeOf :: Unsigned 4 -> Bit -> Unsigned 5 -> WidePlace
  placeOf g h i = unpack (0 ++# (truncateB (pack g) :: BitVector 3) ++# pack h ++# pack i)

  -- ---------------------------------------------------------------------------------------------------------
  -- Matrix results, in groups of 4

  activationScales :: Signal dom (Vec 4 Scale)
  activationScales = pipe (repeat (Scale 0 0)) ((\s t q old -> case s of { Just v | t == ToActivations -> replace q v old; _ -> old }) <$> converted <*> target <*> lane <*> activationScales)
  matrixExponent = pipe 0 ((\ins es -> case ins of { MatrixProduct m -> es !! m; _ -> 0 }) <$> instruction <*> exponents)
  -- Logits have 8 fraction bits instead of 16.
  amountOf (Scale _ e) m l = fromIntegral (extend e - m + (if l then 8 else 0)) :: Unsigned 6

  results = zipWith (\s total -> rescaler (mux multiplying total (pure Nothing)) ((\(Scale m _) -> m) <$> s)
                                          (pipe 0 (amountOf <$> s <*> matrixExponent <*> projecting)))
                    (unbundle activationScales) laneSums :: Vec 4 (Signal dom (Maybe (Signed 32)))
  -- All lanes deliver at the same time, also those that are not used.
  arrived = isJust <$> head results
  resultCount = register 0 ((\active r n -> if not active then 0 else if r then n + 1 else n) <$> running <*> arrived <*> resultCount) :: Signal dom Token
  fours = bundle (map (\r -> let f = pipe (repeat 0) ((\r' old -> maybe old (old <<+) r') <$> r <*> f) in f) results) :: Signal dom (Vec 4 Values)
  lastRow = pipe 0 ((\case { MatrixProduct m -> lastOf m; _ -> 0 }) <$> instruction) :: Signal dom WidePlace
  lastOf m = case m of
    Query -> groupsOf Query; Key -> groupsOf Key; Value -> groupsOf Value; Output -> groupsOf Output
    Gate -> groupsOf Gate; Down -> groupsOf Down; Up -> groupsOf Up
    Embedding -> 0
  groupsOf m = number (rows shape m `div` 4 - 1)
  collected = register Nothing ((\l r n -> if not l && r && truncateB n == (3 :: Unsigned 2) then Just (truncateB (n `shiftR` 2)) else Nothing)
                                <$> projecting <*> arrived <*> resultCount) :: Signal dom (Maybe WidePlace)
  -- The groups of all lanes leave one after the other. A row takes at least 3 cycles, so 4 rows leave enough time.
  leaving = register Nothing ((\c after old -> case (c, old) of
      (Just i, _) -> Just (i, 0)
      (_, Just (i, q)) | q /= after -> Just (i, q + 1)
      _ -> Nothing) <$> collected <*> lastLane <*> leaving) :: Signal dom (Maybe (WidePlace, Lane))
  queue = pipe (repeat (repeat 0)) ((\c new old -> if isJust c then new else old <<+ repeat 0) <$> collected <*> fours <*> queue)
  four = head <$> queue
  collectedAll = (\c k l after -> c && k == Just (l, after)) <$> collecting <*> leaving <*> lastRow <*> lastLane

  projecting = instructionFlag (== MatrixProduct Embedding)
  best = bundle (map list lanes)
   where
    list i = candidates ((&&) <$> instructionStart <*> projecting)
                        ((\l after r n -> if l && i <= after then Candidate n . saturated <$> r else Nothing) <$> projecting <*> lastLane <*> results !! i <*> resultCount)
  scored = flagDelay d3 ((\l r n -> l && r && n == number (vocabulary shape - 1)) <$> projecting <*> arrived <*> resultCount)

  -- ---------------------------------------------------------------------------------------------------------
  -- Vector unit and the memories around it

  -- Groups are counted out by a counter, or come from the matrix results, where the lanes take turns.
  lastGroup = pipe 0 ((\case { OneHead -> 31; WholeModel -> number (modelSize shape `div` 4 - 1); WholeFeed -> number (feedSize shape `div` 4 - 1) }) <$> stretch) :: Signal dom WidePlace
  counting = register Nothing (nextGroup <$> instructionStart <*> instructionFlag (\case { Elementwise {} -> True; _ -> False }) <*> lastGroup <*> counting)
  nextGroup True True _ _ = Just 0
  nextGroup _ _ l (Just i) | i /= l = Just (i + 1)
  nextGroup _ _ _ _ = Nothing
  direct = (\m c k -> if m && not c then k else Nothing) <$> multiplying <*> collecting <*> leaving
  issue = (\a b q l r after -> case (a, b) of
      (Just i, _)      -> Just (q, i, i == l)
      (_, Just (i, k)) -> Just (k, i, i == r && k == after)
      _ -> Nothing) <$> counting <*> direct <*> lane <*> lastGroup <*> lastRow <*> lastLane
  issueLane = maybe 0 (\(q, _, _) -> q) <$> issue
  issuePlace = maybe 0 (\(_, i, _) -> i) <$> issue

  hiddenOut = pipe (errorX "not read") (memoryOf (SNat @2048) (address' <$> issueLane <*> (truncateB <$> issuePlace)) (fmap (\((q, i), v) -> (address' q i, v)) <$> hiddenWrite))
   where address' q i = unpack (pack q ++# pack (i :: HiddenPlace)) :: Unsigned 11
  -- Two memories, each as deep as one UltraRAM.
  wideOut = pipe (errorX "not read") ((\q a b -> if bitToBool q then b else a) <$> pipe 0 (pipe 0 (roundOf <$> issueLane)) <*> wideBank 0 <*> wideBank 1)
  wideBank r = memoryOf (SNat @4096) ((\q b i -> address' q (b + i)) <$> issueLane <*> base <*> issuePlace)
                        ((\case { Just ((q, i), v) | roundOf q == r -> Just (address' q i, v); _ -> Nothing }) <$> wideWrite)
   where address' q i = unpack (pack (lsb q) ++# pack i) :: Unsigned 12

  -- A simple dual-port memory with a register after it.
  memoryOf :: forall n b. (KnownNat b, 1 <= n)
         => SNat n -> Signal dom (Unsigned b) -> Signal dom (Maybe (Unsigned b, Values)) -> Signal dom Values
  memoryOf n at' w = pipe (errorX "not read") (blockRamU NoClearOnReset n (const (errorX "not written")) at' w)

  groups = (\i s from direct' gate h w c k one -> case i of
      Nothing -> Nothing
      Just (_, _, l) -> Just (V.Group (operationOf s gate one) (if from == FromHidden then h else w)
                                      (if direct' then k else case s of { Normalisation _ -> c; Rotation -> c; _ -> repeat 0 }) l))
    <$> foldl (\s _ -> register Nothing s) issue (replicate d3 ()) <*> stepOf <*> source <*> multiplying <*> gating
    <*> hiddenOut <*> wideOut <*> pipe (errorX "not read") constant <*> delayLine d3 (repeat 0) four <*> oneHead
  operationOf s gate one = case s of
    Measurement | one -> V.Measurement V.Elements128
              | modelSize shape == 256 -> V.Measurement V.Elements256
              | modelSize shape == 512 -> V.Measurement V.Elements512
              | otherwise -> V.Measurement V.Elements2048
    Normalisation _ -> V.Normalisation
    Rotation -> V.Rotation
    Transfer -> if gate then V.Activation else V.Addition
  (vectorReady, vectorOut) = V.vectorUnit groups

  -- The results come in the order of the issue.
  outCount = register (0, 0) ((\o m after (q, n) -> case o of
      Just (_, True) -> (0, 0)
      Just _ | m && q /= after -> (q + 1, n)
             | otherwise       -> (0, n + 1)
      _ -> (q, n)) <$> vectorOut <*> multiplying <*> lastLane <*> outCount) :: Signal dom (Lane, WidePlace)
  outPlace = (\m q (k, n) -> (if m then k else q, n)) <$> multiplying <*> lane <*> outCount
  hiddenWrite = pipe Nothing ((\e t o (q, n) -> if isJust e then e else case o of { Just (v, _) | t == ToHidden -> Just ((q, truncateB n), v); _ -> Nothing })
                              <$> embeddingWrite <*> target <*> vectorOut <*> outPlace)
  wideWrite = pipe Nothing ((\a t o (q, n) b c k v -> case (a, o, k) of
      (Just w, _, _) -> Just w
      (_, Just (x, _), _) | t == ToWide -> Just ((q, b + n), x)
      (_, _, Just (i, j)) | c -> Just ((j, i), v)
      _ -> Nothing) <$> attentionWrite <*> target <*> vectorOut <*> outPlace <*> base <*> collecting <*> leaving <*> four)
  vectorWritten = (\t o -> (t == ToHidden || t == ToWide) && maybe False snd o) <$> target <*> vectorOut

  -- A measurement is complete when the unit is ready again. It stops being ready one cycle after the first group.
  measuring = register False ((\i s d old -> case i of
      Just (_, _, True) | s == Measurement -> True
      _ -> old && not d) <$> issue <*> stepOf <*> measured <*> measuring)
  measured = (\a b r -> a && b && r) <$> measuring <*> flagDelay d6 measuring <*> vectorReady

  -- ---------------------------------------------------------------------------------------------------------
  -- INT8 converter, and writing K and V to DRAM

  toInt8 = (\t -> t == ToActivations || t == ToQuery || t == ToKey || t == ToValue) <$> target
  toDram = pipe False ((\t -> t == ToKey || t == ToValue) <$> target)
  (_, small, converted) = quantiser toDram (mux toInt8 vectorOut (pure Nothing))

  -- 64 elements at a time.
  sixteen = pipe (repeat 0) ((\s old -> maybe old (\(_, v) -> old <<+ pack (reverse v)) s) <$> small <*> sixteen) :: Signal dom (Vec 16 (BitVector 32))
  packedAt = register Nothing ((\case
    Just (i, _)
      | (fromIntegral i :: Unsigned 11) .&. 15 == 15
      -> Just (truncateB ((fromIntegral i :: Unsigned 11) `shiftR` 4))
    _ -> Nothing) <$> small) :: Signal dom (Maybe (Unsigned 7))
  packed = (\i v -> (, pack (reverse v)) <$> i) <$> packedAt <*> sixteen

  -- The scale waits until the last elements are in.
  saved = register Nothing (cacheWrite <$> toDram <*> target <*> packed <*> delayLine d2 Nothing converted <*> block <*> writePosition)
  writePosition = pipe 0 ((\r q -> position r + fromIntegral q) <$> request <*> lane) :: Signal dom (Unsigned 13)
  cacheWrite False _ _ _ _ _ = Nothing
  cacheWrite _ t (Just (n, v)) _ b p =
    Just (Write (number (if t == ToKey then keysAt else valuesAt) + unpack (0 ++# pack b ++# pack p ++# (truncateB (pack n) :: BitVector 1))) maxBound v)
  cacheWrite _ t _ (Just (Scale m e)) b p =
    Just (Write (number (if t == ToKey then keyScalesAt else valueScalesAt) + unpack (0 ++# pack b ++# slice d12 d5 p))
                (3 `shiftL` (2 * fromIntegral (truncateB p :: Unsigned 5)))
                (pack (repeat ((truncateB (pack e) :: BitVector 5) ++# (truncateB (pack m) :: BitVector 11)) :: Vec 32 (BitVector 16))))
  cacheWrite _ _ _ _ _ _ = Nothing

  -- At most 3 writes wait, because the next head starts when all have been accepted.
  queueIn, queueOut :: Signal dom (Unsigned 2)
  queueIn = register 0 ((\s n -> if isJust s then n + 1 else n) <$> saved <*> queueIn)
  queueOut = register 0 ((\w a n -> if isJust w && a then n + 1 else n) <$> writes <*> writeAccepted memory <*> queueOut)
  queued = asyncRam d4 queueOut ((\s n -> (,) n <$> s) <$> saved <*> queueIn)
  writes = (\i o w -> if i == o then Nothing else Just w) <$> queueIn <*> queueOut <*> queued
  queueEmpty = (==) <$> queueIn <*> queueOut

  storing = register False ((\c d old -> c || (old && not d)) <$> flagDelay d4 (isJust <$> converted) <*> stored <*> storing)
  stored = (&&) <$> storing <*> queueEmpty
  flushed = (\f r e w -> f && r && e && w) <$> instructionFlag (== Flush) <*> running <*> queueEmpty <*> written memory

-- | Split into elements, element 0 from the lowest bits.
unpackLow :: forall n b. (KnownNat n, KnownNat b) => BitVector (n * b) -> Vec n (BitVector b)
unpackLow = reverse . unpack

-- | Qwen3-1.7B. The candidates can be read one by one when it is not busy.
{-# ANN transformerTop
  (Synthesize
    { t_name   = "transformer"
    , t_inputs =
        [ PortName "clk", PortName "rst", PortName "en"
        , PortName "start", PortName "candidate_place"
        , PortName "burst_accepted", PortName "incoming", PortName "write_accepted", PortName "written"
        ]
    , t_output = PortProduct ""
        [ PortName "busy", PortName "candidate", PortName "burst", PortName "taken", PortName "write" ]
    }) #-}
{-# OPAQUE transformerTop #-}
transformerTop
  :: Clock System -> Reset System -> Enable System
  -> Signal System (Maybe Start)
  -> Signal System (Lane, Index 20)
  -> Signal System Bool -> Signal System (Maybe Beat) -> Signal System Bool -> Signal System Bool
  -> ( Signal System Bool, Signal System (Maybe Candidate)
     , Signal System (Maybe Burst), Signal System Bool, Signal System (Maybe Write) )
transformerTop = exposeClockResetEnable $ \start place' a b c d ->
  let (busy, best, Requests{..}) = transformer qwen3 start (Memory a b c d)
  in (busy, register Nothing ((\l (q, i) -> l !! q !! i) <$> best <*> place'), burst, taken, writeRequest)
