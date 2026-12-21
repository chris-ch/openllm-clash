-- | What the software needs to know about the hardware, as JSON: registers, memory layout and sizes. Everything comes
-- from the definitions that the hardware itself uses.
module Interface (interface) where

import Data.Char (isUpper, toLower)
import Data.List (intercalate)
import OpenLLM.Board.RegisterMap
import OpenLLM.Transformer.Layout
import Prelude

-- | A JSON object. Addresses and sizes are in bytes.
data Value = Number Integer | Object [(String, Value)]

interface :: String
interface = text 0 (Object
  [ ("identification", Number (toInteger identification))
  , ("version", Number (toInteger version))
  , ("registers", Object [(snakeCase (show r), int (byteAddress r)) | r <- [minBound .. maxBound]])
  , ("bits", Object
      [ ("start", int startBit), ("halt", int haltBit), ("busy", int busyBit), ("finished", int finishedBit)
      , ("read_error", int readErrorBit), ("write_error", int writeErrorBit), ("news", int newsBit), ("wanted", int wantedBit)
      , ("writing", int writingBit), ("layers", int layersBit), ("extra", int extraBit), ("valid", int validBit) ])
  , ("positions", int positionCount)
  , ("candidates", int candidateCount)
  , ("candidate_stride", int candidateStride)
  , ("stops", int stopCount)
  , ("answer", int answerCount)
  , ("layers", int layerCount)
  , ("context", int contextLength)
  , ("vocabulary", int (vocabulary qwen3))
  , ("layout", Object
      [ ("header", beats headerAt), ("embedding", beats embeddingAt), ("final_norm", beats finalNormAt)
      , ("rotary", beats rotaryAt), ("layers", beats layersAt), ("layer_stride", beats (layerStride qwen3))
      , ("keys", beats keysAt), ("values", beats valuesAt), ("key_scales", beats keyScalesAt)
      , ("value_scales", beats valueScalesAt), ("end", beats imageEnd) ])
  , ("layer", Object [(name, beats (offset qwen3 part)) | (name, part) <- parts])
  , ("memory_test", Object
      [ ("identification", Number (toInteger testIdentification))
      , ("version", Number (toInteger testVersion))
      , ("registers", Object [(snakeCase (drop 4 (show r)), int (4 * fromIntegral (testAddress r) :: Int)) | r <- [minBound .. maxBound]])
      , ("operations", Object [(snakeCase (show o), int (fromEnum o)) | o <- [minBound .. maxBound :: Operation]]) ])
  ]) ++ "\n"
 where
  int = Number . toInteger
  beats = int . (64 *)
  parts = [("attention_norm", AttentionNorm), ("head_norms", HeadNorms), ("feed_norm", FeedNorm)]
          ++ [(snakeCase (show m), Weights m) | m <- layerMatrices]

text :: Int -> Value -> String
text _ (Number n) = show n
text depth (Object fields) = "{\n" ++ intercalate ",\n" (map line fields) ++ "\n" ++ indent depth ++ "}"
 where
  line (name, value) = indent (depth + 1) ++ show name ++ ": " ++ text (depth + 1) value
  indent n = replicate (2 * n) ' '

snakeCase :: String -> String
snakeCase = drop 1 . concatMap (\c -> if isUpper c then ['_', toLower c] else [c])
