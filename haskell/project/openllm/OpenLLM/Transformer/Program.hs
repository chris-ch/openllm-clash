-- | The steps of the whole model, for one token.
module OpenLLM.Transformer.Program
  ( Instruction(..), Constants(..), Step(..), Source(..), Target(..), Span(..), program
  , headNormsPlace, rotaryPlace
  ) where

import Clash.Prelude
import OpenLLM.Transformer.Layout (Matrix(..))

-- | What a load puts into the memory for constants.
data Constants = HeaderConstants | FinalNormConstants | AttentionNormConstants | FeedNormConstants | HeadNormConstants | RotaryConstants
  deriving (Generic, NFDataX, Show, Eq)

data Step
  = Measurement
  | Normalisation (Unsigned 10)  -- ^ place of the weights in the memory for constants
  | Rotation
  | Transfer
  deriving (Generic, NFDataX, Show, Eq)

data Source = FromHidden | FromWide
  deriving (Generic, NFDataX, Show, Eq)

-- | The last four convert to INT8.
data Target = Nowhere | ToHidden | ToWide | ToActivations | ToQuery | ToKey | ToValue
  deriving (Generic, NFDataX, Show, Eq)

data Span = OneHead | WholeModel
  deriving (Generic, NFDataX, Show, Eq)

data Instruction
  = Load Constants
  | Elementwise Step Source Target Span
  | EmbeddingLookup             -- ^ put the row of the token into the hidden state
  | MatrixProduct Matrix        -- ^ INT8 activations times a matrix; see "OpenLLM.Transformer.Transformer" for where results go
  | Flush                       -- ^ wait until K and V are in DRAM
  | HeadAttention               -- ^ one KV head and its two query heads; results go to the wide memory
  | EachQueryHead (Unsigned 6)  -- ^ go back to this instruction for the next head, until the last one
  | EachKVHead (Unsigned 6)
  | EachLayer (Unsigned 6)
  | OptionalEnd                 -- ^ end here if nobody needs the next token, as for most of a prompt
  | ProgramEnd
  deriving (Generic, NFDataX, Show, Eq)

-- | Places in the memory for constants, in groups of 4. The weights of a model norm are at 0.
headNormsPlace, rotaryPlace :: Unsigned 10
headNormsPlace = 512
rotaryPlace = 576

program :: Vec 64 Instruction
program = opening ++ attention ++ feedForward ++ closing ++ repeat ProgramEnd
 where
  opening
    =  Load HeaderConstants
    :> EmbeddingLookup
    :> Nil
  attention
    =  Load AttentionNormConstants                                               -- 2
    :> Load HeadNormConstants
    :> Load RotaryConstants
    :> Elementwise Measurement FromHidden Nowhere WholeModel
    :> Elementwise (Normalisation 0) FromHidden ToActivations WholeModel
    :> MatrixProduct Query
    :> Elementwise Measurement FromWide Nowhere OneHead                          -- 8
    :> Elementwise (Normalisation headNormsPlace) FromWide ToWide OneHead
    :> Elementwise Rotation FromWide ToQuery OneHead
    :> EachQueryHead 8
    :> MatrixProduct Key
    :> Elementwise Measurement FromWide Nowhere OneHead                          -- 13
    :> Elementwise (Normalisation (headNormsPlace + 32)) FromWide ToWide OneHead
    :> Elementwise Rotation FromWide ToKey OneHead
    :> EachKVHead 13
    :> MatrixProduct Value
    :> Elementwise Transfer FromWide ToValue OneHead                             -- 18
    :> EachKVHead 18
    :> Flush
    :> HeadAttention                                                             -- 21
    :> EachKVHead 21
    :> Elementwise Transfer FromWide ToActivations WholeModel
    :> MatrixProduct Output
    :> Nil
  feedForward
    =  Load FeedNormConstants
    :> Elementwise Measurement FromHidden Nowhere WholeModel
    :> Elementwise (Normalisation 0) FromHidden ToActivations WholeModel
    :> MatrixProduct Gate
    :> MatrixProduct Up
    :> MatrixProduct Down
    :> EachLayer 2
    :> Nil
  closing
    =  OptionalEnd
    :> Load FinalNormConstants
    :> Elementwise Measurement FromHidden Nowhere WholeModel
    :> Elementwise (Normalisation 0) FromHidden ToActivations WholeModel
    :> MatrixProduct Embedding
    :> Nil
