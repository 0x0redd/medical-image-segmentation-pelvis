"""Entry point for nnUNet_predict (v1) on Windows.

nnU-Net v1 preprocesses in child processes and sends the trainer (which holds a lambda) through
multiprocessing; this cannot be pickled with the Windows "spawn" start method. Preprocessing is
therefore run serially in-process (same code, no behavioural change), and the export pool uses threads.
"""
from multiprocessing.pool import ThreadPool

import nnunet.inference.predict as P
from nnunet.inference.predict_simple import main


class _ListQueue(list):
    def put(self, item):
        self.append(item)


def _serial_preprocess(trainer, list_of_lists, output_files, num_processes=2, segs_from_prev_stage=None):
    if segs_from_prev_stage is None:
        segs_from_prev_stage = [None] * len(list_of_lists)
    classes = list(range(1, trainer.num_classes))
    for i in range(len(list_of_lists)):
        q = _ListQueue()
        P.preprocess_save_to_queue(trainer.preprocess_patient, q, [list_of_lists[i]], [output_files[i]],
                                   [segs_from_prev_stage[i]], classes, trainer.plans["transpose_forward"])
        for item in q:
            if item != "end":
                yield item


P.preprocess_multithreaded = _serial_preprocess
P.Pool = ThreadPool

if __name__ == "__main__":
    main()
