import { useMutation } from "@tanstack/react-query";
import { uploadAndProcess } from "../api/processApi";

export function useProcessAudio() {
  return useMutation({
    mutationFn: uploadAndProcess,
  });
}
