-- | The steps of the whole model, for one token.
module OpenLLM.Transformer.Program
  ( Instruction(..), Constants(..), Step(..), Source(..), Target(..), Span(..), program
  , headNormsPlace, rotaryPlace
  ) where

import Clash.Prelude
import OpenLLM.Transformer.Layout (Matrix(..))

-- | What a load puts into the memory for constants.
data Constants = LoadHeader | LoadFinalNorm | LoadAttentionNorm | LoadFeedNorm | LoadHeadNorms | LoadRotary
  deriving (Generic, NFDataX, Show, Eq)

data Step
  = Measuring
  | Normalising (Unsigned 10)  -- ^ place of the weights in the memory for constants
  | Rotating
  | Passing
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
  | Embed                  -- ^ put the row of the token into the hidden state
  | Multiply Matrix        -- ^ INT8 activations times a matrix; see "OpenLLM.Transformer.Transformer" for where results go
  | Flush                  -- ^ wait until K and V are in DRAM
  | Attend                 -- ^ one KV head and its two query heads; results go to the wide memory
  | EachQueryHead (Unsigned 6)  -- ^ go back to this instruction for the next head, until the last one
  | EachKVHead (Unsigned 6)
  | EachLayer (Unsigned 6)
  | StopUnlessWanted       -- ^ end here if nobody needs the next token, as for most of a prompt
  | Finish
  deriving (Generic, NFDataX, Show, Eq)

-- | Places in the memory for constants, in groups of 4. The weights of a model norm are at 0.
headNormsPlace, rotaryPlace :: Unsigned 10
headNormsPlace = 512
rotaryPlace = 576

program :: Vec 64 Instruction
program = begin ++ attention ++ feedForward ++ end ++ repeat Finish
 where
  begin
    =  Load LoadHeader
    :> Embed
    :> Nil
  attention
    =  Load LoadAttentionNorm                                                    -- 2
    :> Load LoadHeadNorms
    :> Load LoadRotary
    :> Elementwise Measuring FromHidden Nowhere WholeModel
    :> Elementwise (Normalising 0) FromHidden ToActivations WholeModel
    :> Multiply Query
    :> Elementwise Measuring FromWide Nowhere OneHead                            -- 8
    :> Elementwise (Normalising headNormsPlace) FromWide ToWide OneHead
    :> Elementwise Rotating FromWide ToQuery OneHead
    :> EachQueryHead 8
    :> Multiply Key
    :> Elementwise Measuring FromWide Nowhere OneHead                            -- 13
    :> Elementwise (Normalising (headNormsPlace + 32)) FromWide ToWide OneHead
    :> Elementwise Rotating FromWide ToKey OneHead
    :> EachKVHead 13
    :> Multiply Value
    :> Elementwise Passing FromWide ToValue OneHead                              -- 18
    :> EachKVHead 18
    :> Flush
    :> Attend                                                                    -- 21
    :> EachKVHead 21
    :> Elementwise Passing FromWide ToActivations WholeModel
    :> Multiply Output
    :> Nil
  feedForward
    =  Load LoadFeedNorm
    :> Elementwise Measuring FromHidden Nowhere WholeModel
    :> Elementwise (Normalising 0) FromHidden ToActivations WholeModel
    :> Multiply Gate
    :> Multiply Up
    :> Multiply Down
    :> EachLayer 2
    :> Nil
  end
    =  StopUnlessWanted
    :> Load LoadFinalNorm
    :> Elementwise Measuring FromHidden Nowhere WholeModel
    :> Elementwise (Normalising 0) FromHidden ToActivations WholeModel
    :> Multiply Embedding
    :> Nil
