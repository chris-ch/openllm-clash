-- | Reads the test vectors written by python/vectors.py.
module OpenLLM.Vectors (Case, field, readVectors, single) where

import qualified Data.List as L
import Data.Maybe (fromMaybe)
import Prelude

type Case = [(String, [Integer])]

readVectors :: String -> IO [Case]
readVectors step = do
  text <- readFile ("test/vectors/" ++ step ++ ".txt")
  pure (map (map parse) (blocks (lines text)))
 where
  parse line = let (name, rest) = break (== ':') line in (name, map read (words (drop 1 rest)))
  blocks ls = case dropWhile null ls of
    [] -> []
    ls' -> let (block, rest) = L.break null ls' in block : blocks rest

field :: String -> Case -> [Integer]
field name = fromMaybe (error ("no field " ++ name)) . lookup name

single :: String -> Case -> Integer
single name c = case field name c of
  [x] -> x
  _ -> error (name ++ " is not a single value")
