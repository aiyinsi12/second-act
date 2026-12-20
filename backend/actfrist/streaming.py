"""Close the iterator when ASGI send fails or cancels between yields."""
import anyio
from fastapi.responses import StreamingResponse


class ManagedStreamingResponse(StreamingResponse):
    def __init__(self, content, on_close, **kwargs):
        super().__init__(content, **kwargs)
        self.on_close = on_close

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                with anyio.CancelScope(shield=True):
                    closer = getattr(self.body_iterator, 'aclose', None)
                    if closer is not None:
                        await closer()
            finally:
                # Also handles failure before the async generator was first advanced.
                self.on_close()
