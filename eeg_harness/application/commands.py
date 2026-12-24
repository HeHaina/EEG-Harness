"""Public dispatch entry point for a local session."""
from .sessions import CommandRegistry as SessionCommands


class CommandRegistry(SessionCommands):
    def dispatch(self, command_id, args, idempotency_key):
        if command_id in self.handlers:
            return super().dispatch(command_id, args, idempotency_key)
        from ..agent.orchestrator import dispatch_study_command
        return dispatch_study_command(self.workspace,self.sid,command_id,args,idempotency_key,args.get("job_id"))
