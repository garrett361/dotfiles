local mark_utils = require("nvim_utils.marks")

vim.cmd([[
  augroup _general_settings
    autocmd!
    autocmd FileType qf,help,man,checkhealth,dap-float,dap-view,query nnoremap <silent> <buffer> q :close<CR>
    autocmd TextYankPost * silent!lua vim.hl.on_yank({higroup = 'Visual', timeout = 200})
    autocmd BufWinEnter * :set formatoptions-=cro
    autocmd FileType qf set nobuflisted
  augroup end
]])

-- Yank ring: https://www.reddit.com/r/neovim/comments/1jv03t1/comment/mm6txbm/?utm_source=share&utm_medium=web3x&utm_name=web3xcss&utm_term=1&utm_content=share_button

-- Shift numbered registers up (1 becomes 2, etc.)
local function yank_shift()
	for i = 9, 1, -1 do
		vim.fn.setreg(tostring(i), vim.fn.getreg(tostring(i - 1)))
	end
end

-- Create autocmd for TextYankPost event
vim.api.nvim_create_autocmd("TextYankPost", {
	callback = function()
		local event = vim.v.event
		if event.operator == "y" then
			yank_shift()
		end
	end,
})

-- -- Auto update global marks
-- vim.api.nvim_create_autocmd("BufLeave", {
-- 	callback = function(args)
-- 		local maybe_global_mark = mark_utils.get_first_global_mark_in_current_file()
-- 		if maybe_global_mark then
-- 			local _, line, col, _ = unpack(vim.fn.getpos("."))
-- 			vim.api.nvim_buf_set_mark(0, maybe_global_mark, line, col, {})
-- 			vim.notify("Updated global mark " .. maybe_global_mark)
-- 		end
-- 	end,
-- 	desc = "Update global marks when we leave a file",
-- })

-- Wrapping and sensible motions in md and tex files:
vim.api.nvim_create_autocmd("FileType", {
	pattern = { "markdown", "tex" },
	callback = function()
		vim.opt_local.wrap = true
		vim.opt_local.linebreak = true
		vim.opt_local.textwidth = 100
		vim.opt_local.colorcolumn = "100"

		-- Buffer-local keymaps for visual line navigation
		local opts = { buffer = true }
		vim.keymap.set("n", "j", "gj", opts)
		vim.keymap.set("n", "k", "gk", opts)
		vim.keymap.set("v", "j", "gj", opts)
		vim.keymap.set("v", "k", "gk", opts)
	end,
})
