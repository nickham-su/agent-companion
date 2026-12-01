"""每通实时电话维护的回复窗口和后台热词快照。"""

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from ..protocol import DeliveryStatus, Receipt
from .hotwords import HOTWORD_REPLY_WINDOW, HotwordSnapshot, select_hotwords

_MIN_REPLY_CHARS = 20


class CallHotwords:
    """状态只在语音事件循环内读写；工作线程只持有本次输入。"""

    def __init__(self) -> None:
        self.snapshot: HotwordSnapshot | None = None
        self._replies: deque[str] = deque(maxlen=HOTWORD_REPLY_WINDOW)
        self._executor: ThreadPoolExecutor | None = None
        self._refresh: asyncio.Future[HotwordSnapshot | None] | None = None
        self._dirty = False
        self._closed = False

    def accept(self, receipt: Receipt) -> None:
        if self._closed or receipt.status != DeliveryStatus.FULL:
            return
        count = 0
        for char in receipt.confirmed:
            if not char.isspace():
                count += 1
                if count > _MIN_REPLY_CHARS:
                    break
        else:
            return
        self._replies.append(receipt.confirmed)
        if self._refresh is None:
            self._start_refresh()
        else:
            self._dirty = True

    def _start_refresh(self) -> None:
        self._dirty = False
        try:
            # 按需创建专用线程池，不与 VAD 共用默认池。
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-hotwords")
            self._refresh = asyncio.get_running_loop().run_in_executor(
                self._executor, select_hotwords, tuple(self._replies)
            )
        except Exception:
            # submit 可能先入队再启动线程；丢弃积压，停止本通后续刷新。
            self.close()
            return
        self._refresh.add_done_callback(self._publish)

    def _publish(self, refresh: asyncio.Future[HotwordSnapshot | None]) -> None:
        try:
            snapshot = refresh.result()
        except (Exception, asyncio.CancelledError):
            snapshot = None
        if refresh is not self._refresh:
            return  # 关闭时已解除绑定，不再发布或提交后续计算。
        self._refresh = None
        self.snapshot = snapshot
        if self._dirty:
            self._start_refresh()  # 合并在途期间的更新，只提交最新的回复窗口。

    def close(self) -> None:
        self._closed = True
        self.snapshot = None
        self._replies.clear()
        self._dirty = False
        refresh, self._refresh = self._refresh, None
        if refresh is not None:
            refresh.cancel()
        executor, self._executor = self._executor, None
        if executor is not None:
            # 挂断不等待正在运行的线程；进程退出仍由线程池回收。
            executor.shutdown(wait=False, cancel_futures=True)
